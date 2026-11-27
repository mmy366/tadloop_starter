"""用 ENCODE REST API 列出候选细胞系和文件（任务 T0.3、T0.4）。

用法：
    python scripts/encode_query.py candidates > docs/candidates_encode.tsv
    python scripts/encode_query.py files ENCSR637XSC "fold change over control" bigWig > docs/files_ENCSR637XSC.tsv

说明：
- 只取 GRCh38、status=released 的文件；preferred_default=True 的是门户默认展示的那份（通常是合并重复后的结果）。
- 字段名如有变动，先在浏览器打开同样的查询（去掉 format=json）看一眼 JSON 结构。
- 结果是"候选"，最终是否采用由 T0.4 的筛选标准决定，并写入 docs/manifest.tsv。
"""

from __future__ import annotations

import sys

import pandas as pd
import requests

BASE = "https://www.encodeproject.org"
HEAD = {"accept": "application/json"}


def search(params: dict) -> list[dict]:
    p = {"format": "json", "limit": "all", "status": "released", **params}
    r = requests.get(f"{BASE}/search/", params=p, headers=HEAD, timeout=300)
    r.raise_for_status()
    return r.json().get("@graph", [])


def experiments(assay_title: str, target: str | None = None) -> pd.DataFrame:
    p = {
        "type": "Experiment",
        "assay_title": assay_title,
        "replicates.library.biosample.donor.organism.scientific_name": "Homo sapiens",
    }
    if target:
        p["target.label"] = target
    rows = []
    for e in search(p):
        bo = e.get("biosample_ontology") or {}
        rows.append(
            {
                "assay": assay_title,
                "experiment": e.get("accession"),
                "biosample": bo.get("term_name") if isinstance(bo, dict) else None,
                "lab": (e.get("lab") or {}).get("title") if isinstance(e.get("lab"), dict) else e.get("lab"),
            }
        )
    return pd.DataFrame(rows)


def candidates() -> pd.DataFrame:
    tabs = {
        "insitu_hic": experiments("in situ Hi-C"),
        "intact_hic": experiments("intact Hi-C"),
        "atac": experiments("ATAC-seq"),
        "dnase": experiments("DNase-seq"),
        "ctcf": experiments("TF ChIP-seq", target="CTCF"),
    }
    cells = sorted(set().union(*[set(t["biosample"].dropna()) for t in tabs.values()]))
    out = pd.DataFrame({"biosample": cells})
    for k, t in tabs.items():
        g = t.groupby("biosample")["experiment"].apply(lambda s: ",".join(sorted(s)))
        out[k] = out["biosample"].map(g)
    has_3d = out["insitu_hic"].notna() | out["intact_hic"].notna()
    return out[has_3d & out["ctcf"].notna() & (out["atac"].notna() | out["dnase"].notna())]


def files(experiment: str, output_type: str, file_format: str) -> pd.DataFrame:
    g = search(
        {
            "type": "File",
            "dataset": f"/experiments/{experiment}/",
            "output_type": output_type,
            "file_format": file_format,
            "assembly": "GRCh38",
        }
    )
    rows = []
    for candidate in g:
        accession = candidate.get("accession")
        # Search results do not reliably include preferred_default or md5sum.
        # Fetching the file detail endpoint returns the complete metadata.
        detail = {}
        if accession:
            r = requests.get(f"{BASE}/files/{accession}/", params={"format": "json"}, headers=HEAD, timeout=300)
            r.raise_for_status()
            detail = r.json()
        f = detail or candidate
        rows.append(
            {
                "experiment": experiment,
                "file": f.get("accession"),
                "output_type": f.get("output_type"),
                "bio_reps": f.get("biological_replicates"),
                "preferred_default": f.get("preferred_default"),
                "md5": f.get("md5sum"),
                "size": f.get("file_size"),
                "url": BASE + f.get("href", ""),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "candidates"
    df = candidates() if cmd == "candidates" else files(sys.argv[2], sys.argv[3], sys.argv[4])
    df.to_csv(sys.stdout, sep="\t", index=False)
