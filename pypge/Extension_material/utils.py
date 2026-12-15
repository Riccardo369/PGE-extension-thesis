import numpy as np
import sympy as sp

from . import Indicators as ind
from . import Operations as op


def scaled_abs_chatterjee_coefficient(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    return float(np.abs(ind.chatterjee_correlation(x[mask], y[mask])) * (np.sum(mask) / len(mask)))


__sympy_node_convertion = {
    
    sp.Add:  op.add,
    sp.Mul:  op.mul,
    sp.Pow:  op.pow,
    sp.sin:  op.sin,
    sp.cos:  op.cos,
    sp.tan:  op.tan,
    sp.exp:  op.exp,
    sp.log:  op.ln,
    sp.Abs:  op.abs,
    sp.sinh: op.sinh,
    sp.cosh: op.cosh,
    sp.tanh: op.tanh
    
}


def convert_sympy_to_invertible_nodes(root):

    def recursion(node):
        
        if(isinstance(node, sp.Number)):   return op.Leaf(float(node))
        elif(isinstance(node, sp.Symbol)): return op.Leaf(node.name)
        elif node.is_Atom:                 return op.Leaf(float(node.evalf()))
        else:
            
            childrens = [c for c in node.args]
            return __sympy_node_convertion[node.func](*[recursion(c) for c in childrens])
        
    return recursion(root)

