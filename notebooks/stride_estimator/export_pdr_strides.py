from pathlib import Path
import argparse
import pandas as pd

from individual_stride_estimator import (
    DEFAULT_BAGS_DIR,
    SCRIPT_DIR,
    K_NEW,
    K_ORIGINAL,
    estimate_bag,
    read_bag,
    participant_for,
)

PERSONAL_K = {
    "Manasa": 0.6681,
    "Lena": 0.7136,
    "Amber": 0.6861,
}


def main():
    parser = argparse.ArgumentParser(
        description="Export global and personalized stride estimates"
    )
    parser.add_argument(
        "--bags-dir",
        type=Path,
        default=DEFAULT_BAGS_DIR
    )
    parser.add_argument(
        "--bag",
        help="Export one recording, e.g. manasa_line2"
    )

    args = parser.parse_args()
    bags_dir = args.bags_dir.expanduser().resolve()

    if not bags_dir.is_dir():
        parser.error(f"Bag directory not found: {bags_dir}")

    output_dir = SCRIPT_DIR / "stride_results" / "pdr_fusion"
    global_dir = output_dir / "global"
    personal_dir = output_dir / "personal"
    global_dir.mkdir(parents=True, exist_ok=True)
    personal_dir.mkdir(parents=True, exist_ok=True)


    if args.bag:
        bags = [bags_dir / args.bag]
    else:
        bags = sorted(
            p for p in bags_dir.iterdir()
            if p.is_dir()
        )

    summary = []

    for bag in bags:
        try:
            if not bag.is_dir():
                raise ValueError("Bag folder does not exist")

            strides, _ = estimate_bag(bag)
            if strides.empty:
                raise ValueError("No valid stride intervals")

            _, _, taps = read_bag(bag)
            first_tap = float(taps[0])
            person = participant_for(bag.name)
            k_personal = PERSONAL_K[person]

            shared = pd.DataFrame({
                "bag": bag.name,
                "participant": person,
                "stride_number":
                    strides["stride_number"].astype(int),
                "start_time_s":
                    strides["start_time_s"],
                "end_time_s":
                    strides["end_time_s"],
                "start_timestamp_s":
                    first_tap + strides["start_time_s"],
                "end_timestamp_s":
                    first_tap + strides["end_time_s"],
                "stride_duration_s":
                    strides["stride_time_s"],
                "weinberg_feature":
                    strides["weinberg_feature"],
            })
            global_df = shared.copy()
            global_df["k_used"] = K_NEW
            global_df["stride_length_m"] = (
                K_NEW * global_df["weinberg_feature"]
            )

            global_df.to_csv(
                global_dir / f"{bag.name}.csv",
                index=False
            )
            personal_df = shared.copy()
            personal_df["k_used"] = k_personal
            personal_df["stride_length_m"] = (
                k_personal * personal_df["weinberg_feature"]
            )
            personal_df.to_csv(
                personal_dir / f"{bag.name}.csv",
                index=False
            )
            global_total = float(
                global_df["stride_length_m"].sum()
            )
            personal_total = float(
                personal_df["stride_length_m"].sum()
            )

            summary.append({
                "bag": bag.name,
                "participant": person,
                "strides": len(shared),
                "k_original": K_ORIGINAL,
                "k_global": K_NEW,
                "k_personal": k_personal,
                "distance_global_m": global_total,
                "distance_personal_m": personal_total,
            })

            print(
                f"{bag.name:32s} "
                f"{len(shared):2d} strides | "
                f"global {global_total:6.2f} m | "
                f"personal {personal_total:6.2f} m"
            )

        except Exception as exc:
            print(
                f"{bag.name:32s} SKIPPED: {exc}"
            )

    if summary:
        summary_df = pd.DataFrame(summary)
        summary_df.to_csv(
            output_dir / "pdr_fusion_summary.csv",
            index=False
        )

    else:
        print("No recordings were exported.")

    print("\nExport completed!")
    print(f"\nGlobal CSVs: {global_dir}")
    print(f"Personal CSVs: {personal_dir}")
    print(
        "\nUse start_timestamp_s and end_timestamp_s "
        "to align stride estimates with yaw data."
    )

if __name__ == "__main__":
    main()