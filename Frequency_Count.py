from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple, Optional
import pandas as pd

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA20_SET = set(AA20)

def parse_sequences_from_text(text: str) -> Tuple[List[str], List[str]]:
    """
    Plain sequences: one sequence per line
    Returns: seq_names, seqs (both uppercased, spaces removed)
    """
    text = (text or "").strip()
    if not text:
        return [], []

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    is_fasta = any(ln.startswith(">") for ln in lines)

    names: List[str] = []
    seqs: List[str] = []

    if is_fasta:
        cur_name: Optional[str] = None
        cur_seq: List[str] = []
        for ln in lines:
            if ln.startswith(">"):
                if cur_name is not None:
                    seqs.append("".join(cur_seq).replace(" ", "").upper())
                    names.append(cur_name)
                cur_name = ln[1:].strip() or f"seq{len(seqs)+1}"
                cur_seq = []
            else:
                cur_seq.append(ln)
        if cur_name is not None:
            seqs.append("".join(cur_seq).replace(" ", "").upper())
            names.append(cur_name)
    else:
        #  one sequence per line
        seqs = [ln.replace(" ", "").upper() for ln in lines]
        names = [f"seq{i}" for i in range(1, len(seqs) + 1)]

    return names, seqs

def compute_counts_and_freqs(seq: str) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, int], int]:
    """
    Returns: counts(20AA), freqs(20AA), ignored_counts(non-standard characters), total_standard_aa
    """
    seq = (seq or "").replace(" ", "").upper()
    c_all = Counter(seq)

    counts = {aa: c_all.get(aa, 0) for aa in AA20}
    total_standard = sum(counts.values())

    ignored = {ch: n for ch, n in c_all.items() if ch not in AA20_SET}
    if total_standard > 0:
        freqs = {aa: counts[aa] / total_standard for aa in AA20}
    else:
        freqs = {aa: 0.0 for aa in AA20}

    return counts, freqs, ignored, total_standard

def build_dataframes(names: List[str], seqs: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per_rows = []
    ignored_rows = []

    # per-seq
    for name, seq in zip(names, seqs):
        counts, freqs, ignored, total_std = compute_counts_and_freqs(seq)
        row = {"Sequence": name, "Length_Standard20AA": total_std, "Length_Raw": len(seq)}
        row.update({f"Count_{aa}": counts[aa] for aa in AA20})
        row.update({f"Freq_{aa}": freqs[aa] for aa in AA20})
        per_rows.append(row)

        if ignored:
            for ch, n in sorted(ignored.items()):
                ignored_rows.append({"Sequence": name, "Char": ch, "Count": n})
        else:
            ignored_rows.append({"Sequence": name, "Char": "(none)", "Count": 0})

    df_per = pd.DataFrame(per_rows)

    # overall aggregated data
    total_counts = {aa: 0 for aa in AA20}
    total_std = 0
    total_raw = sum(len(s) for s in seqs)
    total_ignored = Counter()

    for seq in seqs:
        counts, freqs, ignored, tstd = compute_counts_and_freqs(seq)
        for aa in AA20:
            total_counts[aa] += counts[aa]
        total_std += tstd
        total_ignored.update(ignored)

    if total_std > 0:
        overall_freqs = {aa: total_counts[aa] / total_std for aa in AA20}
    else:
        overall_freqs = {aa: 0.0 for aa in AA20}

    df_overall = pd.DataFrame(
        [{
            "Total_Standard20AA": total_std,
            "Total_RawLength": total_raw,
            **{f"Count_{aa}": total_counts[aa] for aa in AA20},
            **{f"Freq_{aa}": overall_freqs[aa] for aa in AA20},
        }]
    )

    # summary of ignored characters
    ignored_summary = []
    if total_ignored:
        for ch, n in total_ignored.most_common():
            ignored_summary.append({"Sequence": "__OVERALL__", "Char": ch, "Count": n})
    else:
        ignored_summary.append({"Sequence": "__OVERALL__", "Char": "(none)", "Count": 0})

    df_ignored = pd.DataFrame(ignored_rows + ignored_summary)

    return df_overall, df_per, df_ignored

def write_excel(df_overall: pd.DataFrame, df_per: pd.DataFrame, df_ignored: pd.DataFrame, out_path: str) -> None:
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_overall.to_excel(writer, index=False, sheet_name="Overall")
        df_per.to_excel(writer, index=False, sheet_name="PerSequence")
        df_ignored.to_excel(writer, index=False, sheet_name="IgnoredChars")

        # Readability: freeze the first row
        for sheet in ["Overall", "PerSequence", "IgnoredChars"]:
            ws = writer.book[sheet]
            ws.freeze_panes = "A2"

            # 简单自动列宽（避免太窄）
            for col in ws.columns:
                max_len = 0
                col_letter = col[0].column_letter
                for cell in col[:2000]:  # 防止极端大表
                    if cell.value is None:
                        continue
                    max_len = max(max_len, len(str(cell.value)))
                ws.column_dimensions[col_letter].width = min(max(10, max_len + 2), 40)

if __name__ == "__main__":
    # Paste sequences here
    INPUT = """
    "MSGRGKGGKGLGKGGAKRHRKVLRDNIQGITKPAIRRLARRGGVKRISGLIYEETRGVLKVFLENVIRDAVTYTEHAKRKTVTAMDVVYALKRQGRTLYGFGG",
    "MARTKQTARKSTGGKAPRKQLATKAARKSAPATGGVKKPHRYRPGTVALREIRRYQKSTELLIRKLPFQRLVREIAQDFKTDLRFQSAAIGALQEASEAYLVGLFEDTNLCAIHAKRVTIMPKDIQLARRIRGERA",
    "MSEGSVTNAQKKDGKKRKRSRKESYSIYVYKVLKQVHPDTGISSKAMGIMNSFVNDIFERIAGEASRLAHYNKRSTITSREIQTAVRLLLPGELAKHAVSEGTKAVTKYTSSK",
    "MSGRGKQGGKARAKAKSRSSRAGLQFPVGRVHRLLRKGNYAERVGAGAPVYLAAVLEYLTAEILELAGNAARDNKKTRIIPRHLQLAIRNDEELNKLLGKVTIAQGGVLPNIQAVLLPKKTESHHKAKGK",
    "WGRGRGRWY",
    "MGSSHHHHHHAMAAPRMPEAAPRVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKLFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRAEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCYSSCMGGMNRRPILTIITLEDSSGNLLGRDSFEVRVCACAGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD",
    "MPRRRRSSSRPVRRRRRPRVSRRRRRRGGRRRR",
    "MPKKKKSSSKPVKKKKKPKVSKKKKKKGGKKKK",
    "RRGGRGGYDRGGYRGRGGDRGGFRGGRGGGDRG",
    "RGRGGRGRGGRGRGGRGRGGRGRGG",
    "RRALSRRALSRRALS",
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYPEA",
    "KKRPKPGGWNTGGSRYPGQGSPGGNRYPPQGGGGWGQPHGGGWGQPHGGGWGQPHGGGWGQPHGGGWGQGGGTHSQWNKPSKPKTNMKHMAGAAAAGAVVGGLGGYMLGSAMSRPIIHFGSDYEDRYYRENMHRYPNQVYYRPMDEYSNQNNFVHDCVNITIKQHTVTTTTKGENFTETDVKMMERVVEQMCITQYERESQAYYQRGSS",
    "LEIRAAALRRRNTALRTRVAELRQRVQRLRNEVSQYETRYGPL",
    "MQELVATERREVATMQELVATWKDEVAMMRGEVATWKDEVAMMRGEVATWKDEVATVRGEVATWKELGAQKAAVQLEKMEDNGDNGDSGDNGDLGDNGDLGDNGDSEDSGDCGDVGDNGDSGDCGGSGDNGANGDNGDRGDNGDSGDSGDCGNGRDSGANGDLGDYGDSGGSGDNGDRDSGDSGDNGANGDCEDNGDIRDIGDIGDSGDTGDNRDSGVNGDSGDSGANGDLGDNGDIGDIGDSGDTGDNRDSGVNGDSGDNGANGDSGDNGDIGDSEDNGDVGTLEHHHHHH",
    "MGSYGSHHHHHHGSQAKHKQRKRLKSSCKRHPLYVDFSDVGWNDWIVAPPGYHAFYCHGECPFPLADHLNSTNHAIVQTLVNSVNSKIPKACCVPTELSAISMLYLDENEKVVLKNYQDMVVEGCGCR",
    "TDEQQQRPQEEEEEEEDEKPQCKGKDKHCQRPRGSQSKMRKPQQEEDDDDEEEQPQCVETDKGCQRQSKTEEQQQRPEEEEKPDCDEKDKHQSQWQEQQDEDEDEDEDDEDEQIPSHPPRRPSHGKREQDEDEDEDEDKPRPSRSQGKREQDQDQDEDEDEDEDQPRKSREWRSKKTQPRRPRQEEPRERGWQEQEDEDEDEDEEYGRTPSYPPRRPSHGKHEDDEDEDEEEDQPRPDHPPQRPSRPEQQEPRGRG",
    """

    names, seqs = parse_sequences_from_text(INPUT)
    if not seqs:
        raise SystemExit("No sequences were parsed. Please check the INPUT content.")

    df_overall, df_per, df_ignored = build_dataframes(names, seqs)
    out_file = "aa_frequency1.xlsx"
    write_excel(df_overall, df_per, df_ignored, out_file)

    print(f"Excel generated：{out_file}")
