"""Dicionário de aliases de estabelecimentos comerciais com categorias confirmadas.

Permite busca case-insensitive por correspondência exata ou substring,
adição de novos estabelecimentos e persistência em arquivo CSV referencial.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_MERCHANT_ALIASES_PATH = (
    Path(__file__).resolve().parents[2] / "datasets" / "reference" / "merchant_aliases.csv"
)


@dataclass
class MerchantEntry:
    """Representação de um estabelecimento e seus metadados."""

    nome: str
    aliases: list[str] = field(default_factory=list)
    categoria: str = ""
    subcategoria: str = ""
    origem: str = "configuracao_inicial"


class MerchantDictionary:
    """Mantém e consulta o catálogo de estabelecimentos conhecidos e aliases confirmados."""

    def __init__(self, path: Path | str | None = None) -> None:
        """Carrega os aliases de estabelecimentos a partir de arquivo CSV.

        Parâmetros:
            path: Caminho opcional para o arquivo CSV. Se None, utiliza o caminho padrão
                  em 'datasets/reference/merchant_aliases.csv'.
        """
        if path is None:
            self.path = DEFAULT_MERCHANT_ALIASES_PATH
        else:
            self.path = Path(path)

        self.entries: list[MerchantEntry] = []
        self._load()

    def _load(self) -> None:
        """Lê os registros do arquivo CSV se o arquivo existir."""
        self.entries.clear()
        if not self.path.exists():
            return

        with open(self.path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                nome = (row.get("nome") or "").strip()
                if not nome:
                    continue
                aliases_raw = (row.get("aliases") or "").strip()
                aliases = [a.strip() for a in aliases_raw.split("|") if a.strip()]
                categoria = (row.get("categoria") or "").strip()
                subcategoria = (row.get("subcategoria") or "").strip()
                origem = (row.get("origem") or "configuracao_inicial").strip()

                self.entries.append(
                    MerchantEntry(
                        nome=nome,
                        aliases=aliases,
                        categoria=categoria,
                        subcategoria=subcategoria,
                        origem=origem,
                    )
                )

    def lookup(self, merchant_name: str) -> dict[str, str] | None:
        """Busca um estabelecimento pelo nome ou variação textual.

        Estratégia de correspondência:
        1. Correspondência exata (case-insensitive) contra 'nome' ou qualquer alias.
        2. Correspondência por substring: verifica se algum alias ou nome conhecido
           está contido em 'merchant_name'.
        3. Retorna None se não houver correspondência.

        Parâmetros:
            merchant_name: Nome ou fragmento de texto a ser consultado.

        Retorno:
            Dicionário com as chaves 'nome', 'categoria', 'subcategoria' e 'origem',
            ou None caso não haja correspondência.
        """
        if not merchant_name:
            return None

        query_upper = str(merchant_name).strip().upper()
        if not query_upper:
            return None

        # 1. Correspondência exata contra 'nome' ou aliases (case-insensitive)
        for entry in self.entries:
            if query_upper == entry.nome.upper():
                return {
                    "nome": entry.nome,
                    "categoria": entry.categoria,
                    "subcategoria": entry.subcategoria,
                    "origem": entry.origem,
                }
            for alias in entry.aliases:
                if query_upper == alias.upper():
                    return {
                        "nome": entry.nome,
                        "categoria": entry.categoria,
                        "subcategoria": entry.subcategoria,
                        "origem": entry.origem,
                    }

        # 2. Correspondência por substring: verifica se algum alias conhecido está contido no texto
        # Ordenamos os candidatos pelo comprimento decrescente do padrão para priorizar
        # correspondências mais específicas (ex.: 'CEMIG DISTRIBUICAO S.A' antes de 'CEMIG').
        candidates: list[tuple[int, MerchantEntry]] = []
        for entry in self.entries:
            patterns = set(entry.aliases)
            patterns.add(entry.nome)
            for pat in patterns:
                pat_upper = pat.strip().upper()
                if pat_upper and pat_upper in query_upper:
                    candidates.append((len(pat_upper), entry))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best_match = candidates[0][1]
            return {
                "nome": best_match.nome,
                "categoria": best_match.categoria,
                "subcategoria": best_match.subcategoria,
                "origem": best_match.origem,
            }

        # 3. Retorna None se não houver correspondência
        return None

    def add_merchant(
        self,
        nome: str,
        aliases: list[str],
        categoria: str,
        subcategoria: str = "",
        origem: str = "usuario",
    ) -> None:
        """Adiciona um novo estabelecimento ou atualiza um existente no dicionário.

        Parâmetros:
            nome: Nome canônico do estabelecimento.
            aliases: Lista de variações textuais/aliases associados.
            categoria: Categoria oficial associada.
            subcategoria: Subcategoria opcional.
            origem: Identificador da fonte ('usuario', 'configuracao_inicial', etc.).
        """
        nome_clean = nome.strip()
        nome_upper = nome_clean.upper()
        clean_aliases = [a.strip() for a in aliases if a.strip()]

        existing_entry: MerchantEntry | None = None
        for entry in self.entries:
            if entry.nome.upper() == nome_upper:
                existing_entry = entry
                break

        if existing_entry is not None:
            existing_entry.categoria = categoria.strip()
            existing_entry.subcategoria = subcategoria.strip()
            existing_entry.origem = origem.strip()
            known_aliases_upper = {a.upper() for a in existing_entry.aliases}
            for a in clean_aliases:
                if a.upper() not in known_aliases_upper:
                    existing_entry.aliases.append(a)
                    known_aliases_upper.add(a.upper())
        else:
            self.entries.append(
                MerchantEntry(
                    nome=nome_clean,
                    aliases=clean_aliases,
                    categoria=categoria.strip(),
                    subcategoria=subcategoria.strip(),
                    origem=origem.strip(),
                )
            )

    def save(self, path: Path | str | None = None) -> None:
        """Salva o dicionário de volta no arquivo CSV usando separador ';'.

        Parâmetros:
            path: Caminho de destino opcional. Se None, utiliza o caminho atual da instância.
        """
        target_path = Path(path) if path is not None else self.path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        with open(target_path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["nome", "aliases", "categoria", "subcategoria", "origem"])
            for entry in self.entries:
                aliases_str = "|".join(entry.aliases)
                writer.writerow([
                    entry.nome,
                    aliases_str,
                    entry.categoria,
                    entry.subcategoria,
                    entry.origem,
                ])

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, merchant_name: str) -> bool:
        return self.lookup(merchant_name) is not None
