from __future__ import annotations

import numpy as np

from scipy.linalg import cho_factor, cho_solve

def direction(d,g,dc,beta,ridge):
 parts=[d[None,:]]
 if dc is not None:parts.append(dc/np.sqrt(len(g)))
 if beta:parts.append(np.sqrt(beta/len(g))*g)
 x=np.concatenate(parts);return (d-x.T@cho_solve(cho_factor(x@x.T+ridge*np.eye(len(x)),lower=True),x@d))/ridge
