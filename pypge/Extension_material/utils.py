import numpy as np
import sympy as sp

import Indicators as ind
import Operations as op


def scaled_chatterjee_coefficient(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    return ind.chatterjee_correlation(x[mask], y[mask]) * (np.sum(mask) / len(mask))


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


if(__name__ == "__main__"):
    
    def double_visit(sympy_node, invertible_node, level):
        for c1, c2 in zip(sympy_node.args, invertible_node.get_childrens()): double_visit(c1, c2, level + 1)
        print(f"{' '*level}: {sympy_node} ({sympy_node.func}) | {invertible_node} ({type(invertible_node)})")

    C_0, x, y = sp.symbols('C_0 x y')
    expr_parziale = C_0 * sp.sin(x) / y - 2.0

    tree = convert_sympy_to_invertible_nodes(expr_parziale)
    print("Espressione parziale:", expr_parziale)
    print("Albero espressione parziale:", tree)
    
    double_visit(expr_parziale, tree, 0)

