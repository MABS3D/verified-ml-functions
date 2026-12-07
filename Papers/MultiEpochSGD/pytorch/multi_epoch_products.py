"""Varianza del prodotto scalare casuale e momenti con riuso dello stesso campione."""
import torch

def gaussian_product(eta,n):
    if n<0 or not 0<=eta<=2/3:raise ValueError("servono N non negativo e passo tra 0 e 2/3")
    second=1-2*eta+3*eta.square();mean=1-eta
    return second.pow(n)-mean.square().pow(n),2*n*eta.square()

def repeated_moment(features,p,eta,n,k):
    if features.ndim!=1 or p.shape!=features.shape or n<0 or k<0 or (p<0).any() or not torch.isclose(p.sum(),p.new_tensor(1.)):raise ValueError("legge discreta non valida")
    return (p@(1-eta*features.square()).pow(k)).pow(n)
