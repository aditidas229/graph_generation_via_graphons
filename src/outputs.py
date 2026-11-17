import json

def format_summary_table(dataset_name, results_by_variant, runs, batch_size):
    """Prints a dynamically aligned results comparison table."""
    # Define fixed column widths to guarantee pipe alignment
    col_metrics = 14
    col_percents = 12
    
    header = (
        f"\n{'='*165}\n"
        f"DATASET: {dataset_name.upper()} ({runs} runs x {batch_size} graphs | Mean ± SE)\n"
        f"{'='*165}\n"
        f"{'Variant':<16} | {'Deg':^{col_metrics}} | {'Clus':^{col_metrics}} | {'Orbit':^{col_metrics}} | "
        f"{'Spec':^{col_metrics}} | {'Wavelet':^{col_metrics}} | {'Ratio':^{col_metrics}} | "
        f"{'Valid%':^{col_percents}} | {'V.U.N.%':^{col_percents}} | {'Prop%':^{col_percents}}\n"
        f"{'-'*165}"
    )
    
    rows = [header]
    for variant, stats in results_by_variant.items():
        # Build the combined string first so lengths are absolute
        deg_s = f"{stats['Deg'][0]:.4f}±{stats['Deg'][1]:.3f}"
        clus_s = f"{stats['Clus'][0]:.4f}±{stats['Clus'][1]:.3f}"
        orbit_s = f"{stats['Orbit'][0]:.4f}±{stats['Orbit'][1]:.3f}"
        spec_s = f"{stats['Spec'][0]:.4f}±{stats['Spec'][1]:.3f}"
        wave_s = f"{stats['Wavelet'][0]:.4f}±{stats['Wavelet'][1]:.3f}"
        ratio_s = f"{stats['Ratio'][0]:.2f}±{stats['Ratio'][1]:.2f}"
        valid_s = f"{stats['Valid'][0]:.1f}±{stats['Valid'][1]:.1f}"
        vun_s = f"{stats['VUN'][0]:.1f}±{stats['VUN'][1]:.1f}"
        prop_s = f"{stats['Property'][0]:.1f}±{stats['Property'][1]:.1f}"
        
        row = (
            f"{variant:<16} | "
            f"{deg_s:^{col_metrics}} | "
            f"{clus_s:^{col_metrics}} | "
            f"{orbit_s:^{col_metrics}} | "
            f"{spec_s:^{col_metrics}} | "
            f"{wave_s:^{col_metrics}} | "
            f"{ratio_s:^{col_metrics}} | "
            f"{valid_s:^{col_percents}} | "
            f"{vun_s:^{col_percents}} | "
            f"{prop_s:^{col_percents}}"
        )
        rows.append(row)
        
    rows.append("=" * 165)
    return "\n".join(rows)

def print_results_from_json(json_path="results/synthetic_results.json", runs=5, batch_size=100):
    with open(json_path, "r") as f:
        all_outputs = json.load(f)

    for dataset_name, dataset_summary in all_outputs.items():
        print(format_summary_table(dataset_name, dataset_summary, runs=runs, batch_size=batch_size))

if __name__ == "__main__":
    print_results_from_json("results/synthetic_results.json")