import sympy

C, x, y = sympy.symbols('C x y')
expr = x - y

def ispeziona_albero(nodo, livello=0):
    indent = "  " * livello
    # Stampa: tipo di nodo (func), rappresentazione, e se è una foglia (is_Atom)
    print(f"{indent}{nodo.func.__name__}")
    
    # Se non è un atomo, ha dei figli dentro .args
    #if not nodo.is_Atom:
    for i, figlio in enumerate(nodo.args):
        ispeziona_albero(figlio, livello + 1)

ispeziona_albero(expr)