import pandas as pd
import re
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "malaysia_news_sentiment.csv")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "neutral_for_review.csv")

POSITIVE_PATTERNS = [
    r'\bsurge[sd]?\b', r'\bsoar[sd]?\b', r'\brally\b', r'\brallies\b',
    r'\bstrength\w*\b', r'\brecord\b', r'\bwin[s]?\b', r'\bwinner\b',
    r'\bvictory\b', r'\bbreakthrough\b', r'\bboost[s]?\b', r'\boptimis\w+\b',
    r'\bgain[s]?\b', r'\bgrowth\b', r'\bexpansion\b', r'\brecover\w*\b',
    r'\brebound[s]?\b', r'\bupbeat\b', r'\bbeat\s+forecast\b', r'\bexceed\w*\b',
    r'\bchampion\b', r'\baward\w*\b', r'\bgold\b', r'\bsuccess\b', r'\bthrive\b',
    r'\bimprove\w*\b', r'\brising\b', r'\bupgrade\b', r'\bconfiden\w*\b',
    r'\bpositive\b', r'\bstrong\w*\b', r'\bmomentum\b', r'\bresilien\w*\b',
    r'\bcelebrat\w*\b', r'\btop\b', r'\blead\w*\b', r'\bmilestone\b',
]

NEGATIVE_PATTERNS = [
    r'\bplung\w*\b', r'\bcrash\w*\b', r'\bfell\b', r'\bfall\w*\b', r'\bweak\w*\b',
    r'\bdecline\b', r'\bloss\b', r'\bdrop\b', r'\bcrisis\b', r'\bscandal\b',
    r'\bcorruption\b', r'\bgraft\b', r'\blayoff\b', r'\blay\s+off\b',
    r'\bretrench\w*\b', r'\bdeath\b', r'\bkill\w*\b', r'\bfatal\b', r'\bd[i]?e[ds]\b',
    r'\baccident\b', r'\bcrash\b', r'\bflood[s]?\b', r'\bdisaster\b',
    r'\bwors\w*\b', r'\bturmoil\b', r'\bprotest\w*\b', r'\barrest\w*\b',
    r'\bdrug[s]?\b', r'\billegal\b', r'\bcrime\b', r'\bcriminal\b', r'\bgang\b',
    r'\bfire\b', r'\bburn\b', r'\bbust\w*\b', r'\bthreat\b', r'\bconce\w*\b',
    r'\banxious\b', r'\bfear\b', r'\bworry\b', r'\bstruggl\w*\b',
    r'\bdownturn\b', r'\bslowdown\b', r'\bunemployment\b', r'\bhit\b',
    r'\bwound\w*\b', r'\binjur\w*\b', r'\bvictim\b', r'\bevacuat\w*\b',
    r'\bmaut\b', r'\bcedera\b', r'\bdakwa\b', r'\brasuah\b', r'\bjenayah\b',
    r'\btahan\b', r'\bmeninggal\b', r'\bkemalangan\b', r'\bbanjir\b',
]

NEUTRAL_PATTERNS = [
    r'\breport[s]?\b', r'\bupdate\b', r'\bdata\b', r'\bprojection\b',
    r'\bestimate\b', r'\bforecast\b', r'\bannounc\w*\b', r'\bstatement\b',
    r'\bschedule\b', r'\bresult[s]?\b', r'\breview\b', r'\banalysis\b',
    r'\boutlook\b', r'\bindicat\w*\b', r'\bmeasure\b', r'\bplan\b',
    r'\bbudget\b', r'\bpolicy\b', r'\bguideline\b', r'\bproposal\b',
]


def classify_headline(headline: str) -> str:
    if not isinstance(headline, str):
        return 'uncertain'

    hl = headline.lower()

    pos_score = sum(1 for p in POSITIVE_PATTERNS if re.search(p, hl))
    neg_score = sum(1 for n in NEGATIVE_PATTERNS if re.search(n, hl))
    neu_score = sum(1 for n in NEUTRAL_PATTERNS if re.search(n, hl))

    if pos_score > neg_score:
        return 'biased_positive'
    elif neg_score > pos_score:
        return 'biased_negative'
    elif neu_score > 0:
        return 'neutral'
    else:
        return 'uncertain'


def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 55)
    print("DATASET AUDIT — malaysia_news_sentiment.csv")
    print("=" * 55)
    print(f"Total rows: {len(df)}")
    print(f"\nSentiment distribution:")
    counts = df['sentiment'].value_counts()
    for label, count in counts.items():
        gap = count - 120
        print(f"  {label:>10s}: {count:3d}  ( {'+' if gap > 0 else ''}{gap} from target 120 )")
    print(f"\n  {'TOTAL':>10s}: {counts.sum():3d}")

    neutral_df = df[df['sentiment'] == 'neutral'].copy()
    print(f"\nNeutral rows: {len(neutral_df)}")

    neutral_df['bias_flag'] = neutral_df['text'].apply(classify_headline)
    flag_counts = neutral_df['bias_flag'].value_counts()
    print(f"\nBias classification of neutral rows:")
    for flag, cnt in flag_counts.items():
        print(f"  {flag:>20s}: {cnt}")

    cols = ['id', 'text', 'sentiment', 'category', 'language', 'source', 'date', 'bias_flag']
    neutral_df[cols].to_csv(OUTPUT_PATH, index=False)
    print(f"\nExported to: {OUTPUT_PATH}")
    print("Done.")


if __name__ == '__main__':
    main()
