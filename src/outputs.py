def format_summary_table(dataset_name, results_by_variant, runs, batch_size):
    """Prints a results comparison table."""
    header = (
        f"\n{'='*150}\n"
        f"DATASET: {dataset_name.upper()} ({runs} runs x {batch_size} graphs | Mean ± SE)\n"
        f"{'='*150}\n"
        f"{'Variant':<16} | {'Deg':^12} | {'Clus':^12} | {'Orbit':^12} | {'Spec':^12} | "
        f"{'Wavelet':^12} | {'Ratio':^11} | {'Valid%':^10} | {'V.U.N.%':^10} | {'Prop%':^10}\n"
        f"{'-'*150}"
    )
    rows = [header]
    for variant, stats in results_by_variant.items():
        row = (
            f"{variant:<16} | "
            f"{stats['Deg'][0]:6.4f}±{stats['Deg'][1]:5.3f} | "
            f"{stats['Clus'][0]:6.4f}±{stats['Clus'][1]:5.3f} | "
            f"{stats['Orbit'][0]:6.4f}±{stats['Orbit'][1]:5.3f} | "
            f"{stats['Spec'][0]:6.4f}±{stats['Spec'][1]:5.3f} | "
            f"{stats['Wavelet'][0]:6.4f}±{stats['Wavelet'][1]:5.3f} | "
            f"{stats['Ratio'][0]:6.2f}±{stats['Ratio'][1]:4.2f} | "
            f"{stats['Valid'][0]:5.1f}±{stats['Valid'][1]:4.1f} | "
            f"{stats['VUN'][0]:5.1f}±{stats['VUN'][1]:4.1f} | "
            f"{stats['Property'][0]:5.1f}±{stats['Property'][1]:4.1f}"
        )
        rows.append(row)
    rows.append("=" * 150)
    return "\n".join(rows)