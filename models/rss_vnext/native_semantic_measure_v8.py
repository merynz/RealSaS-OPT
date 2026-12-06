"""V8 semantic quadrature on independently reviewed native labels."""
import torch


def class_balanced_area_mean_v8(values,labels,area):
    """Equal observed-class risk, area integral inside each class.

    Preserves subdivided surface area and prevents a large wing from
    suppressing a small equipment region. Absent classes supply no
    separate class mean. This does not calibrate deployment prevalence.
    """
    if (values.ndim!=1 or labels.shape!=values.shape or area.shape!=values.shape
            or not len(values) or labels.dtype!=torch.long or bool((labels<0).any())
            or any(t.device!=values.device for t in (labels,area))
            or not values.is_floating_point() or not area.is_floating_point()
            or not bool(torch.isfinite(values).all() and torch.isfinite(area).all())
            or bool((area<0).any())):
        raise ValueError("NATIVE_SEMANTIC_AREA_MEASURE_DOMAIN")
    # FP64 ratios avoid overflow and preserve tiny positive reviewed parts.
    # Areas are fixed teacher quadrature; gradients only through values.
    a=area.detach().double()
    groups=[]
    for c in labels.unique(sorted=True):
        m=labels==c;den=a[m].sum()
        if not bool(den>0):raise ValueError("NATIVE_SEMANTIC_CLASS_NO_AREA")
        groups.append((values[m].double()*(a[m]/den)).sum())
    return torch.stack(groups).mean().to(values.dtype)
