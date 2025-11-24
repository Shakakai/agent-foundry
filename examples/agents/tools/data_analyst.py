"""
Mock tools for the data analyst agent.

These tools simulate common data analysis operations that an agent might use
to analyze datasets, calculate statistics, and generate insights.
"""
from typing import Any,Dict,List,Optional, Dict, List, Optional, Any


def calculate_statistics(data: List[float]) -> Dict[str, float]:
    """
    Calculate basic statistical measures for a dataset.

    Args:
        data: List of numerical values to analyze

    Returns:
        Dictionary containing mean, median, std_dev, min, and max
    """
    if not data:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std_dev": 0.0,
            "min": 0.0,
            "max": 0.0,
            "count": 0
        }

    sorted_data = sorted(data)
    n = len(data)
    mean = sum(data) / n

    # Calculate median
    if n % 2 == 0:
        median = (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2
    else:
        median = sorted_data[n//2]

    # Calculate standard deviation
    variance = sum((x - mean) ** 2 for x in data) / n
    std_dev = variance ** 0.5

    return {
        "mean": round(mean, 2),
        "median": round(median, 2),
        "std_dev": round(std_dev, 2),
        "min": round(min(data), 2),
        "max": round(max(data), 2),
        "count": n
    }


def calculate_trend(data: List[float]) -> Dict[str, Any]:
    """
    Calculate the trend direction and magnitude for a time series.

    Args:
        data: List of values ordered by time

    Returns:
        Dictionary with trend direction, slope, and change percentage
    """
    if len(data) < 2:
        return {
            "direction": "insufficient_data",
            "slope": 0.0,
            "percent_change": 0.0
        }

    # Simple linear trend using first and last points
    first_val = data[0]
    last_val = data[-1]

    if first_val == 0:
        percent_change = 0.0
    else:
        percent_change = ((last_val - first_val) / abs(first_val)) * 100

    slope = (last_val - first_val) / len(data)

    if abs(percent_change) < 5:
        direction = "stable"
    elif percent_change > 0:
        direction = "increasing"
    else:
        direction = "decreasing"

    return {
        "direction": direction,
        "slope": round(slope, 2),
        "percent_change": round(percent_change, 2),
        "start_value": round(first_val, 2),
        "end_value": round(last_val, 2)
    }


def detect_outliers(data: List[float], threshold: float = 2.0) -> Dict[str, Any]:
    """
    Detect outliers in a dataset using standard deviation method.

    Args:
        data: List of numerical values
        threshold: Number of standard deviations to consider as outlier (default 2.0)

    Returns:
        Dictionary with outlier count, indices, and values
    """
    if len(data) < 3:
        return {
            "outlier_count": 0,
            "outliers": [],
            "outlier_indices": []
        }

    stats = calculate_statistics(data)
    mean = stats["mean"]
    std_dev = stats["std_dev"]

    if std_dev == 0:
        return {
            "outlier_count": 0,
            "outliers": [],
            "outlier_indices": []
        }

    outliers = []
    outlier_indices = []

    for i, value in enumerate(data):
        z_score = abs((value - mean) / std_dev)
        if z_score > threshold:
            outliers.append(value)
            outlier_indices.append(i)

    return {
        "outlier_count": len(outliers),
        "outliers": [round(x, 2) for x in outliers],
        "outlier_indices": outlier_indices,
        "threshold_used": threshold
    }


def compare_periods(period1: List[float], period2: List[float]) -> Dict[str, Any]:
    """
    Compare statistics between two time periods.

    Args:
        period1: Data from first period
        period2: Data from second period

    Returns:
        Dictionary with comparison metrics and changes
    """
    stats1 = calculate_statistics(period1)
    stats2 = calculate_statistics(period2)

    if stats1["mean"] == 0:
        mean_change_pct = 0.0
    else:
        mean_change_pct = ((stats2["mean"] - stats1["mean"]) / abs(stats1["mean"])) * 100

    return {
        "period1_mean": stats1["mean"],
        "period2_mean": stats2["mean"],
        "mean_change": round(stats2["mean"] - stats1["mean"], 2),
        "mean_change_percent": round(mean_change_pct, 2),
        "period1_count": stats1["count"],
        "period2_count": stats2["count"],
        "variability_change": round(stats2["std_dev"] - stats1["std_dev"], 2)
    }


def calculate_correlation(data1: List[float], data2: List[float]) -> Dict[str, Any]:
    """
    Calculate correlation between two datasets.

    Args:
        data1: First dataset
        data2: Second dataset

    Returns:
        Dictionary with correlation coefficient and interpretation
    """
    if len(data1) != len(data2) or len(data1) < 2:
        return {
            "correlation": 0.0,
            "strength": "invalid_data",
            "n_points": 0
        }

    # Calculate Pearson correlation coefficient
    n = len(data1)
    mean1 = sum(data1) / n
    mean2 = sum(data2) / n

    numerator = sum((data1[i] - mean1) * (data2[i] - mean2) for i in range(n))

    var1 = sum((x - mean1) ** 2 for x in data1)
    var2 = sum((x - mean2) ** 2 for x in data2)

    if var1 == 0 or var2 == 0:
        correlation = 0.0
    else:
        denominator = (var1 * var2) ** 0.5
        correlation = numerator / denominator

    # Interpret strength
    abs_corr = abs(correlation)
    if abs_corr >= 0.7:
        strength = "strong"
    elif abs_corr >= 0.4:
        strength = "moderate"
    elif abs_corr >= 0.2:
        strength = "weak"
    else:
        strength = "very_weak"

    direction = "positive" if correlation >= 0 else "negative"

    return {
        "correlation": round(correlation, 3),
        "strength": strength,
        "direction": direction,
        "n_points": n
    }


def segment_data(data: List[float], n_segments: int = 3) -> Dict[str, Any]:
    """
    Segment data into equal-sized groups for analysis.

    Args:
        data: Dataset to segment
        n_segments: Number of segments to create (default 3)

    Returns:
        Dictionary with segment statistics
    """
    if len(data) < n_segments:
        return {
            "segments": [],
            "error": "Not enough data points for requested segments"
        }

    segment_size = len(data) // n_segments
    segments = []

    for i in range(n_segments):
        start = i * segment_size
        if i == n_segments - 1:
            # Last segment gets remaining data
            end = len(data)
        else:
            end = (i + 1) * segment_size

        segment_data = data[start:end]
        stats = calculate_statistics(segment_data)

        segments.append({
            "segment_number": i + 1,
            "start_index": start,
            "end_index": end - 1,
            "mean": stats["mean"],
            "count": stats["count"]
        })

    return {
        "n_segments": n_segments,
        "segments": segments
    }
