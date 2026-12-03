from __future__ import annotations

def matched_pd(left, right, anchor):
    """Real common Pd, no interpolation; choose minimum FT at that common Pd."""
    def index(curve):
        result = {}
        for p in curve:
            pd = round(p['Pd'], 12)
            if p['Pd'] < anchor-1e-12:
                continue
            if pd not in result or (p['FT'], p['Fa']) < (result[pd]['FT'], result[pd]['Fa']):
                result[pd] = p
        return result
    a, b = index(left), index(right)
    shared = sorted(a.keys() & b.keys())
    if not shared:
        return dict(matched=False, anchor=anchor,
                    left_max_Pd=max((p['Pd'] for p in left), default=None),
                    right_max_Pd=max((p['Pd'] for p in right), default=None))
    pd = shared[0]
    return dict(matched=True, anchor=anchor, actual_Pd=pd, full=a[pd], control=b[pd])
