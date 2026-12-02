"""Exact multiplicity-weighted scikit-learn1.2 OAS covariance geometry."""
import numpy as np


def shrinkage(cov,n):
    d=len(cov);mu=float(np.trace(cov)/d);alpha=float(np.mean(cov**2))
    denominator=(float(n)+1)*(alpha-mu*mu/d)
    return 1. if denominator<=0 else min((alpha+mu*mu)/denominator,1.)


def geometry(normal,weights):
    n=float(np.sum(weights));center=np.sum(normal*weights[:,None],axis=0,dtype=np.float64)/n
    shifted=normal-center;cov=(shifted.T*weights)@shifted/n
    std=np.sqrt(np.maximum(np.diag(cov),0));std[std<1e-6]=1.
    amount=shrinkage(cov,n);mu=float(np.trace(cov)/len(cov))
    if mu<=0:raise ValueError('Normal covariance is degenerate')
    values,basis=np.linalg.eigh((1-amount)*cov+amount*mu*np.eye(len(cov)))
    if values.min()<=0:raise ValueError('OAS covariance is not positive definite')
    whitener=(basis/np.sqrt(values))@basis.T
    return center,np.diag(1/std),whitener,cov
