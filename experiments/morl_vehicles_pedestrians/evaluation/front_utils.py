"""Functions shared by the scripts that read the results of a front (evaluate_front.py, morl_analysis.py and
front_results.py): name of the models, dominance, medians and text of the numbers. This file is not meant to be run."""
import re

import numpy as np

NAME = re.compile(r"_w(\d+)_(\d+)_seed(\d+)$")  # weights (in %) and training seed at the end of the name of a model


def dominates(a, b):
    """a dominates b: it is not worse in either objective (both minimized) and is better in at least one."""
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def median(values):
    """Median of the values that are not missing (None if there is none)."""
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


def num(x, nd=1):
    """Number with nd decimal places (— if missing)."""
    return "—" if x is None else f"{x:.{nd}f}"


def value_range(values, nd=1):
    """'median [minimum–maximum]' (only the median, if there is one value)."""
    v = [x for x in values if x is not None]
    if len(v) <= 1:
        return num(median(v), nd)
    return f"{num(median(v), nd)} [{num(min(v), nd)}–{num(max(v), nd)}]"


def shorten(names, n=3):
    """The first n names and how many are left."""
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")
