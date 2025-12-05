import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns

# ==================== DATA ====================
# Before and After scores from your study
before_scores = [17, 21, 13, 24, 18, 21, 20, 13, 15, 12,
                 11, 13, 16, 21, 15, 10, 21, 21, 21, 19, 22]

after_scores = [18, 28, 14, 24, 29, 21, 22, 25, 22, 19,
                18, 21, 22, 21, 20, 21, 23, 23, 21, 18, 21]


# ==================== FUNCTIONS ====================
def calculate_differences(before, after):
    """Calculate differences (After - Before)"""
    differences = []
    for i in range(len(before)):
        diff = after[i] - before[i]
        differences.append(diff)
    return differences


def calculate_mean(data):
    """Calculate mean of a dataset"""
    return sum(data) / len(data)


def calculate_std_dev(data):
    """Calculate standard deviation"""
    mean = calculate_mean(data)
    variance = sum((x - mean) ** 2 for x in data) / (len(data) - 1)
    return np.sqrt(variance)


def calculate_std_error(data):
    """Calculate standard error of the mean"""
    return calculate_std_dev(data) / np.sqrt(len(data))


def calculate_t_value(mean_diff, std_error):
    """Calculate t-value for paired t-test"""
    return mean_diff / std_error


def perform_paired_ttest(before, after):
    """Perform complete paired t-test analysis"""
    # Calculate differences
    diffs = calculate_differences(before, after)

    # Basic statistics
    n = len(before)
    mean_before = calculate_mean(before)
    mean_after = calculate_mean(after)
    mean_diff = calculate_mean(diffs)
    std_dev = calculate_std_dev(diffs)
    std_error = calculate_std_error(diffs)

    # Calculate t-value
    t_stat = calculate_t_value(mean_diff, std_error)
    df = n - 1

    # Calculate p-value (one-tailed)
    p_value = stats.t.sf(abs(t_stat), df)  # one-tailed p-value

    # Critical t-value at alpha = 0.05 (one-tailed)
    t_critical = stats.t.ppf(0.95, df)

    return {
        'n': n,
        'mean_before': mean_before,
        'mean_after': mean_after,
        'mean_diff': mean_diff,
        'std_dev': std_dev,
        'std_error': std_error,
        't_stat': t_stat,
        'df': df,
        'p_value': p_value,
        't_critical': t_critical,
        'differences': diffs
    }


def print_results(results):
    """Print formatted results"""
    print("=" * 60)
    print("PAIRED T-TEST ANALYSIS: Perceived Employability Study")
    print("=" * 60)

    print("\n1. DESCRIPTIVE STATISTICS:")
    print("-" * 40)
    print(f"Sample Size (n): {results['n']}")
    print(f"Mean Before: {results['mean_before']:.4f}")
    print(f"Mean After: {results['mean_after']:.4f}")
    print(f"Mean Difference (After - Before): {results['mean_diff']:.4f}")
    print(f"Standard Deviation of Differences: {results['std_dev']:.4f}")
    print(f"Standard Error: {results['std_error']:.4f}")

    print("\n2. INFERENTIAL STATISTICS (One-tailed test):")
    print("-" * 40)
    print(f"t-statistic: {results['t_stat']:.4f}")
    print(f"Degrees of Freedom (df): {results['df']}")
    print(f"Critical t-value (α=0.05): {results['t_critical']:.4f}")
    print(f"p-value: {results['p_value']:.6f}")

    print("\n3. HYPOTHESIS TESTING DECISION:")
    print("-" * 40)
    if results['t_stat'] > results['t_critical']:
        print("✓ REJECT the null hypothesis (H₀)")
        print("  There is a significant increase in perceived employability.")
    else:
        print("✗ FAIL to reject the null hypothesis (H₀)")
        print("  No significant change in perceived employability.")

    print(
        f"\nSignificance: {'SIGNIFICANT' if results['p_value'] < 0.05 else 'NOT SIGNIFICANT'} (p {'<' if results['p_value'] < 0.05 else '>'} 0.05)")


# ==================== GRAPHING FUNCTIONS ====================
def create_visualizations(before, after, results):
    """Create comprehensive visualizations"""
    diffs = results['differences']

    # Set up subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Perceived Employability: Before vs After BSCS Program',
                 fontsize=16, fontweight='bold')

    # 1. Box Plot Comparison
    axes[0, 0].boxplot([before, after], labels=['Before', 'After'])
    axes[0, 0].set_title('Box Plot: Before vs After Scores')
    axes[0, 0].set_ylabel('Perceived Employability Score')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Bar Chart of Means
    labels = ['Before', 'After']
    means = [results['mean_before'], results['mean_after']]
    bars = axes[0, 1].bar(labels, means, color=['lightcoral', 'lightgreen'])
    axes[0, 1].set_title('Mean Scores Comparison')
    axes[0, 1].set_ylabel('Mean Score')
    axes[0, 1].set_ylim([0, max(means) + 5])

    # Add value labels on bars
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                        f'{mean:.2f}', ha='center', va='bottom')

    # 3. Histogram of Differences
    axes[1, 0].hist(diffs, bins=10, color='skyblue', edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(results['mean_diff'], color='red', linestyle='--',
                       linewidth=2, label=f'Mean Diff: {results["mean_diff"]:.2f}')
    axes[1, 0].set_title('Distribution of Score Differences (After - Before)')
    axes[1, 0].set_xlabel('Difference Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Individual Student Change Plot
    student_nums = range(1, len(before) + 1)
    axes[1, 1].plot(student_nums, before, 'o-', label='Before', alpha=0.7)
    axes[1, 1].plot(student_nums, after, 's-', label='After', alpha=0.7)
    axes[1, 1].set_title('Individual Student Changes')
    axes[1, 1].set_xlabel('Student Number')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Additional Summary Plot
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    # Create jittered scatter plot
    jitter_before = np.array(before) + np.random.normal(0, 0.1, len(before))
    jitter_after = np.array(after) + np.random.normal(0, 0.1, len(after))

    ax2.scatter(jitter_before, jitter_after, alpha=0.7, color='blue', s=50)

    # Add identity line (y = x)
    min_val = min(min(before), min(after))
    max_val = max(max(before), max(after))
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--',
             label='No Change Line', alpha=0.5)

    # Add regression line
    z = np.polyfit(before, after, 1)
    p = np.poly1d(z)
    ax2.plot([min_val, max_val], [p(min_val), p(max_val)], 'g-',
             label=f'Regression: y = {z[0]:.2f}x + {z[1]:.2f}', alpha=0.7)

    ax2.set_xlabel('Before Score')
    ax2.set_ylabel('After Score')
    ax2.set_title('Relationship Between Before and After Scores')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add correlation coefficient
    correlation = np.corrcoef(before, after)[0, 1]
    ax2.text(0.05, 0.95, f'Correlation (r) = {correlation:.3f}',
             transform=ax2.transAxes, fontsize=12,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.show()


# ==================== MAIN PROGRAM ====================
def main():
    """Main program execution"""
    print("\n" + "=" * 60)
    print("PERCEIVED EMPLOYABILITY ANALYSIS PROGRAM")
    print("BSCS Program: Before vs Near-After Assessment")
    print("=" * 60)

    # Perform analysis
    results = perform_paired_ttest(before_scores, after_scores)

    # Print results
    print_results(results)

    # Individual student analysis
    print("\n4. INDIVIDUAL STUDENT ANALYSIS:")
    print("-" * 40)
    print(f"{'Student':^8} {'Before':^8} {'After':^8} {'Difference':^12} {'Change':^10}")
    print("-" * 50)

    for i in range(len(before_scores)):
        diff = after_scores[i] - before_scores[i]
        change = "↑ Increase" if diff > 0 else ("↓ Decrease" if diff < 0 else "No Change")
        print(f"{i + 1:^8} {before_scores[i]:^8} {after_scores[i]:^8} {diff:^12} {change:^10}")

    # Summary of changes
    pos_changes = sum(1 for d in results['differences'] if d > 0)
    neg_changes = sum(1 for d in results['differences'] if d < 0)
    no_changes = sum(1 for d in results['differences'] if d == 0)

    print("\n5. CHANGE SUMMARY:")
    print("-" * 40)
    print(f"Students with increased scores: {pos_changes} ({pos_changes / results['n'] * 100:.1f}%)")
    print(f"Students with decreased scores: {neg_changes} ({neg_changes / results['n'] * 100:.1f}%)")
    print(f"Students with no change: {no_changes} ({no_changes / results['n'] * 100:.1f}%)")

    # Create visualizations
    print("\n6. GENERATING VISUALIZATIONS...")
    create_visualizations(before_scores, after_scores, results)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


# ==================== EXECUTION ====================
if __name__ == "__main__":
    main()