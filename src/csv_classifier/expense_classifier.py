"""Etapa 2 — Classificação de despesas em categorias financeiras.

Utiliza dicionário auxiliar de estabelecimentos com prioridade sobre o modelo
de Machine Learning (TF-IDF + Regressão Logística). Avalia score de confiança
e margem entre top-1 e top-2 para direcionar casos ambíguos para revisão.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .constants import (
    CATEGORIA_TRANSFERENCIA_PESSOAS,
    Natureza,
    TratamentoFinanceiro,
    StatusClassificacao,
    LIMIAR_CONFIANCA_PADRAO,
    LIMIAR_MARGEM_PADRAO,
)

try:
    from .merchant_dictionary import MerchantDictionary
except ImportError:
    class MerchantDictionary:  # type: ignore[no-redef]
        """Placeholder caso merchant_dictionary ainda não esteja implementado."""
        pass


from .description_normalizer import extract_merchant_name
from .person_transfer import is_person_transfer

DEFAULT_MODEL_PATH = Path("artifacts/classifier/financial_transaction_classifier.joblib")


def _lookup_merchant(
    merchant_dict: Any, nome: str
) -> tuple[str, str | None] | None:
    """Busca estabelecimento no dicionário auxiliar.

    Suporta métodos comuns como lookup(), get(), ou acesso direto via [].
    Retorna (categoria, subcategoria) caso encontrado com categoria confirmada,
    ou None caso contrário.
    """
    if merchant_dict is None or not isinstance(nome, str) or not nome.strip():
        return None

    nome_clean = nome.strip()
    match = None

    if hasattr(merchant_dict, "lookup") and callable(merchant_dict.lookup):
        match = merchant_dict.lookup(nome_clean)
    elif hasattr(merchant_dict, "get") and callable(merchant_dict.get):
        match = merchant_dict.get(nome_clean)
    elif hasattr(merchant_dict, "__getitem__"):
        try:
            match = merchant_dict[nome_clean]
        except (KeyError, TypeError):
            match = None

    if match is None:
        return None

    # Normalizar retorno: tupla/lista, dict ou objeto
    if isinstance(match, str):
        return match, None
    if isinstance(match, (tuple, list)):
        cat = str(match[0]) if len(match) > 0 and match[0] else None
        subcat = str(match[1]) if len(match) > 1 and match[1] else None
        if cat:
            return cat, subcat
        return None
    if isinstance(match, dict):
        cat = match.get("categoria") or match.get("categoria_prevista") or match.get("category")
        subcat = match.get("subcategoria") or match.get("subcategory")
        if cat:
            return str(cat), str(subcat) if subcat else None
        return None

    cat = getattr(match, "categoria", getattr(match, "categoria_prevista", getattr(match, "category", None)))
    subcat = getattr(match, "subcategoria", getattr(match, "subcategory", None))
    if cat:
        return str(cat), str(subcat) if subcat else None

    return None


class ExpenseClassifier:
    """Classificador de despesas de consumo em categorias oficiais (Etapa 2)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        merchant_dict: MerchantDictionary | None = None,
        confidence_threshold: float = LIMIAR_CONFIANCA_PADRAO,
        margin_threshold: float = LIMIAR_MARGEM_PADRAO,
    ) -> None:
        """Carrega o modelo treinado e o dicionário de estabelecimentos.

        Args:
            model_path: Caminho para o modelo treinado salvo em formato joblib.
                Padrão: artifacts/classifier/financial_transaction_classifier.joblib.
            merchant_dict: Dicionário opcional de estabelecimentos conhecidos.
            confidence_threshold: Limiar mínimo de score para aceitar a classificação (0 a 1).
            margin_threshold: Diferença mínima entre o 1º e 2º maiores scores.
        """
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)

        # Resolução do caminho do modelo
        if model_path is None:
            p = DEFAULT_MODEL_PATH
            if not p.is_file():
                # Tentar a partir da raiz do repositório
                repo_root = Path(__file__).resolve().parent.parent.parent
                p_repo = repo_root / DEFAULT_MODEL_PATH
                if p_repo.is_file():
                    p = p_repo
            self.model_path = p
        else:
            self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Modelo de classificação não encontrado em: {self.model_path.resolve()}"
            )

        self.model = joblib.load(self.model_path)

        # Obter classes conhecidas pelo modelo
        if hasattr(self.model, "classes_"):
            self.classes_ = np.array(self.model.classes_)
        elif hasattr(self.model, "named_steps") and "classifier" in self.model.named_steps:
            self.classes_ = np.array(self.model.named_steps["classifier"].classes_)
        else:
            self.classes_ = np.array([])

        # Inicialização do dicionário de estabelecimentos
        if merchant_dict is None:
            try:
                from .merchant_dictionary import MerchantDictionary as DictClass
                self.merchant_dict: MerchantDictionary | None = DictClass()
            except Exception:
                self.merchant_dict = None
        else:
            self.merchant_dict = merchant_dict

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """Classifica as despesas presentes no DataFrame.

        Processa somente registros onde tratamento_financeiro == 'DESPESA'
        e status_classificacao não seja previamente 'REVISAO_NECESSARIA'.

        Para cada registro elegível:
        0. (ordem: dicionário, regra de transferência a pessoa, modelo ML)
        1. Consulta o merchant_dictionary usando a coluna 'nome_estabelecimento'.
           Se encontrado com categoria confirmada:
           - categoria_prevista = categoria correspondente
           - subcategoria = subcategoria correspondente (se disponível)
           - confianca = 1.0 (confirmação direta)
           - status_classificacao = CLASSIFICADA
           - observacao = 'Classificado por dicionário de estabelecimentos: {nome}'

        2. Se não houver correspondência, aplica o modelo ML na 'descricao_normalizada':
           - Obtém probabilidades via predict_proba
           - top1_score = score máximo
           - top2_score = segundo maior score
           - margin = top1_score - top2_score
           - Se top1_score >= confidence_threshold E margin >= margin_threshold:
             - categoria_prevista = categoria prevista
             - confianca = top1_score (float 0-1)
             - status_classificacao = CLASSIFICADA
           - Caso contrário:
             - categoria_prevista = categoria prevista (melhor estimativa)
             - confianca = top1_score
             - status_classificacao = REVISAO_NECESSARIA
             - observacao com justificativa (baixa confiança ou margem ambígua)

        3. Para registros onde tratamento_financeiro != DESPESA:
           - status_classificacao = NAO_APLICAVEL
           - Não define categoria_prevista

        Returns:
            DataFrame modificado com as colunas de classificação preenchidas.
        """
        result = df.copy()

        # Garantir presença e tipo das colunas de resultado
        for col in ["categoria_prevista", "subcategoria", "observacao"]:
            if col not in result.columns:
                result[col] = None
            else:
                result[col] = result[col].astype(object)

        if "confianca" not in result.columns:
            result["confianca"] = np.nan
        else:
            result["confianca"] = result["confianca"].astype(float)

        if "status_classificacao" not in result.columns:
            result["status_classificacao"] = None
        else:
            result["status_classificacao"] = result["status_classificacao"].astype(object)

        if result.empty:
            return result

        # 3. Registros onde tratamento_financeiro != DESPESA -> NAO_APLICAVEL (preservando revisões)
        if "tratamento_financeiro" in result.columns:
            non_despesa_mask = result["tratamento_financeiro"] != TratamentoFinanceiro.DESPESA
            preserve_mask = result["status_classificacao"].isin(
                [
                    StatusClassificacao.REVISAO_NECESSARIA,
                    StatusClassificacao.AGUARDANDO_CONFIRMACAO,
                ]
            )
            result.loc[non_despesa_mask & (~preserve_mask), "status_classificacao"] = StatusClassificacao.NAO_APLICAVEL
            despesa_mask = result["tratamento_financeiro"] == TratamentoFinanceiro.DESPESA
        else:
            despesa_mask = pd.Series(True, index=result.index)

        # Identificar elegíveis: tratamento_financeiro == DESPESA e status != REVISAO_NECESSARIA prévio
        already_review_mask = result["status_classificacao"] == StatusClassificacao.REVISAO_NECESSARIA
        eligible_mask = despesa_mask & (~already_review_mask)
        eligible_indices = result[eligible_mask].index

        has_merchant_col = "nome_estabelecimento" in result.columns
        has_natureza_col = "natureza" in result.columns
        has_original_col = "descricao_original" in result.columns
        ml_candidate_indices: list[Any] = []

        # 1. Checagem prioritária no dicionário de estabelecimentos
        for idx in eligible_indices:
            matched = False
            if self.merchant_dict is not None and has_merchant_col:
                nome = result.at[idx, "nome_estabelecimento"]
                if pd.notna(nome) and str(nome).strip():
                    nome_str = str(nome).strip()
                    match = _lookup_merchant(self.merchant_dict, nome_str)
                    if match is not None:
                        cat, subcat = match
                        if cat:
                            result.at[idx, "categoria_prevista"] = cat
                            if subcat is not None:
                                result.at[idx, "subcategoria"] = subcat
                            result.at[idx, "confianca"] = 1.0
                            result.at[idx, "status_classificacao"] = StatusClassificacao.CLASSIFICADA
                            result.at[idx, "observacao"] = (
                                f"Classificado por dicionário de estabelecimentos: {nome_str}"
                            )
                            matched = True

            if not matched and has_natureza_col and has_original_col:
                if result.at[idx, "natureza"] == Natureza.TRANSFERENCIA_SAIDA:
                    original = result.at[idx, "descricao_original"]
                    if isinstance(original, str) and is_person_transfer(original):
                        nome_obs = None
                        if has_merchant_col:
                            nome_col = result.at[idx, "nome_estabelecimento"]
                            if pd.notna(nome_col) and str(nome_col).strip():
                                nome_obs = str(nome_col).strip()
                        if nome_obs is None:
                            nome_obs = extract_merchant_name(original) or ""
                        result.at[idx, "categoria_prevista"] = CATEGORIA_TRANSFERENCIA_PESSOAS
                        result.at[idx, "subcategoria"] = None
                        result.at[idx, "confianca"] = 1.0
                        result.at[idx, "status_classificacao"] = StatusClassificacao.CLASSIFICADA
                        result.at[idx, "observacao"] = (
                            f"Transferência para pessoa física: {nome_obs}"
                        )
                        matched = True

            if not matched:
                ml_candidate_indices.append(idx)

        # 2. Classificação supervisionada via modelo ML
        if ml_candidate_indices:
            text_col = "descricao_normalizada" if "descricao_normalizada" in result.columns else (
                "descricao_original" if "descricao_original" in result.columns else "descricao"
            )

            texts = result.loc[ml_candidate_indices, text_col].fillna("").astype(str).tolist()
            probas = self.model.predict_proba(texts)
            classes = self.classes_

            for pos, idx in enumerate(ml_candidate_indices):
                row_probas = probas[pos]
                sorted_indices = np.argsort(row_probas)[::-1]
                top1_idx = sorted_indices[0]
                top2_idx = sorted_indices[1] if len(sorted_indices) > 1 else top1_idx

                top1_cat = str(classes[top1_idx])
                top1_score = float(row_probas[top1_idx])
                top2_score = float(row_probas[top2_idx]) if len(sorted_indices) > 1 else 0.0
                margin = top1_score - top2_score

                result.at[idx, "categoria_prevista"] = top1_cat
                result.at[idx, "confianca"] = top1_score

                if top1_score >= self.confidence_threshold and margin >= self.margin_threshold:
                    result.at[idx, "status_classificacao"] = StatusClassificacao.CLASSIFICADA
                else:
                    result.at[idx, "status_classificacao"] = StatusClassificacao.REVISAO_NECESSARIA
                    reasons: list[str] = []
                    if top1_score < self.confidence_threshold:
                        reasons.append(
                            f"confiança baixa ({top1_score:.2f} < limiar {self.confidence_threshold:.2f})"
                        )
                    if margin < self.margin_threshold:
                        top2_cat = str(classes[top2_idx])
                        reasons.append(
                            f"margem ambígua ({margin:.2f} < limiar {self.margin_threshold:.2f} vs '{top2_cat}')"
                        )
                    obs = "Revisão necessária: " + "; ".join(reasons)
                    result.at[idx, "observacao"] = obs

        return result
