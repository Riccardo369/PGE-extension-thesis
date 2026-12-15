import numpy as np

from . import NonInvertibleFunctions as nif

class OperationNode:

    def __init__(self, max_channels, name = None):
        
        if(type(max_channels) not in [int] and max_channels != float("inf")): raise ValueError(f"Max channels must be a int number, cannot be {max_channels}")
        
        #Channel numbers
        self._max_channels = max_channels
        
        #Father
        self._father = None
        
        #Set parameters
        self.set_name(name)
        
        self._childrens = []
        
        self._memories = dict()   
        
        self._memories["forward"] = None
        self._memories["backward"] = None
    
    #Sort all children nodes (useful for str and see if 2 tree are equals)
    def sort_internal_nodes(self):
        
        def recursion(node):
            
            for i in node._childrens: recursion(i)
            
            if(isinstance(node, Leaf)): return
            
            else: node._childrens = sorted(node._childrens, key = lambda x: str(x))
        
        recursion(self)
        
        return self

    def __eq__(self, x):
        
        #Check if this node is of this type
        if(not isinstance(x, type(self))): return False
        return str(self) == str(x)

    def __str__(self):
        if(isinstance(self, Leaf)): return self._name if type(self._name) == "str" else str(self._name)
        return f"{self.__class__.__name__}({', '.join([str(x) for x in self._childrens])})"
    
    def __repr__(self):
        return str(self)
    
    def _index_child(self, node):
        
        for i, child in enumerate(self._childrens):
            if(id(child) == id(node)): return i
            
        return None
     
    #Delete a connection
    def free_connection(self, child):
 
        if(len(self.get_childrens()) == 0): raise ValueError(f"This node has {len(self.get_childrens())}, it is not possible to remove another child")
        
        if(not issubclass(type(child), OperationNode)): raise ValueError(f"Child must be a Operation node type, not a {type(child)}")
        
        index = self._index_child(child)
        if(index == None): raise ValueError(f"Child {child} are not a child of {self}")
        
        del self._childrens[index]
        child._father = None

        return self
    
    #Create a connection
    def new_connection(self, child):

        if(self._max_channels == len(self.get_childrens())): raise ValueError(f"This node has {len(self.get_childrens())}, can have max {self._max_channels}, it is not possible to add a new child")
        
        if(not issubclass(type(child), OperationNode)): raise ValueError(f"Child must be a Operation node type, not a {type(child)}")
        
        index = self._index_child(child)
        if(index != None): raise ValueError(f"This child {child} is already like child (not form, like the real child in memory), it is not possible to add again in childrens {self._childrens}, otherwise it will create a acycle graph (not acceptable)")

        self._childrens.append(child)
        child._father = self

        return self
     
    def is_constant(self):
        return type(self._name) in [int, float] or (np.isscalar(self._name) and type(self._name) != str)
    
    def is_node_present_in_sub_tree(self, node):
        
        if(not isinstance(node, OperationNode)): raise ValueError(f"Node {node} must be an OperationNode")
        
        def recursion(n):
            return any([recursion(c) for c in n.get_childrens()] + [id(n) == id(node)])

        return recursion(self)
    
    def get_max_channels(self):
        return self._max_channels
           
    def get_channels(self):
        return len(self._childrens)
    
    def accept_number_childrens(self, k):
        return k <= self._max_channels
        
    def get_name(self):
        return self._name
        
    def get_father(self):
        return self._father
    
    def get_childrens(self):
        return list(self._childrens)
    
    #GET MEMORY ZONE
    def get_memory(self, memory_name):
        if(memory_name not in self._memories.keys()): return None
        value = self._memories[memory_name]
        return value.copy() if isinstance(value, np.ndarray) else value

    #Return all node of subtree
    def get_all_subtree_nodes(self):
        
        def recursion(n):
            result = [n]
            for c in n.get_childrens(): result += recursion(c)
            return result
        
        return recursion(self)

    #SET MEMORY ZONE
    def set_memory(self, memory_name, value, target_len):
        
        if(not isinstance(value, np.ndarray) and type(value) not in [float, int] and not isinstance(value, np.generic) and value != None): raise ValueError(f"Memory must contains only a numpy tensor or a number float / int, not a {type(value)}")

        if(value is None): self._memories[memory_name] = None
        
        else:
            
            val_arr = np.asarray(value)
            if val_arr.ndim == 0: value = np.full(target_len, float(value))
            self._memories[memory_name] = value
            
        return self
    
    def set_name(self, name):        
        if(not self._check_type_name(name)): raise ValueError(f"For this node {self.__class__.__name__}, {name} like name is not acceptable")
        self._name = name
        return self

    #CALCULATION AND AUTOMATICALLY SET MEMORY ALL SUB TREE ZONE
    def forward_calculation_memory_sub_tree(self, inputs_dict, target_len):
               
        def recursion(node):
            for child in node.get_childrens(): recursion(child)
            if(type(node) == Leaf): node.set_memory("forward", inputs_dict[node.get_name()] if type(node.get_name()) == str else node.get_name(), target_len)
            else: node.set_memory("forward", node.__class__.forward_calculation([x.get_memory("forward") for x in node.get_childrens()]), target_len)
 
        with np.errstate(divide='ignore', invalid='ignore'):  
                
            recursion(self)
        
        return self

    def backward_calculation_memory_sub_tree(self, output, target_len):
        
        self.set_memory("backward", output, target_len)
        
        def recursion(node):
            
            if(not issubclass(type(node), Leaf)):
                for child, backward in zip(node.get_childrens(), node.__class__.backward_calculation([x.get_memory("forward") for x in node.get_childrens()], node.get_memory("backward"))):                
                    child.set_memory("backward", backward, target_len)
                    recursion(child)
                    
        with np.errstate(divide='ignore', invalid='ignore'):  

            recursion(self)
        
        return self 
    
    #CHECK OPERATION ZONE
    def _check_type_name(self, name):
        return True

    def check_input_domain(i, input):
        return True
    
    def check_output_domain(output):
        return True
    
    #NODE METHODS (valid only for the node, not for the all sub tree). For correct functions, the require memory must be calculated already
    

    #Calculate forward value. REQUIRE forwards from childrens
    def forward_calculation(real_inputs):
        return NotImplemented

    #Calculate backward value. REQUIRE backward from father and forward from childrens
    def backward_calculation(real_inputs, expected_output):
        return NotImplemented
    
    def connect_childrens(self, childrens):
        for c in childrens: self.new_connection(c.copy_sub_tree())
        return self

    #Copy all sub tree
    def copy_sub_tree(self):
        
        result = self.__class__(self._name) if(self.__class__.__name__ == "Leaf") else self.__class__()
        
        for child in self._childrens:
            result.new_connection(child.copy_sub_tree())

        return result
      






class UnaryOperationNode(OperationNode):
    def __init__(self):
        super().__init__(1)
        
class BinaryOperationNode(OperationNode):
    def __init__(self):
        super().__init__(2)
             
class ChainOperationNode(OperationNode):
    def __init__(self):
        super().__init__(float("inf"))
        
    def accept_number_childrens(self, k):
        return k > 0 and k < self.get_max_channels()

class Leaf(OperationNode):
    def __init__(self, label):
        super().__init__(0, label)
    
    def _check_type_name(self, name):
        return (type(name) in [str, int, float] and not isinstance(name, np.ndarray)) or np.isscalar(name)
    
    def is_variable(self):
        return type(self.get_name()) in [str]
    
    def forward_calculation(real_inputs):
        raise ValueError("It is a leaf, it is not possible to do a forward calculation, it has no children")
    
    def backward_calculation(real_inputs, expected_output):
        raise ValueError("It is a leaf, it is not possible to do a backward calculation, it has no children")
    


class add(ChainOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
        
    def __str__(self):
        return f"{self.__class__.__name__}({', '.join([str(x) for x in self.get_childrens()])})"

    def forward_calculation(forward_inputs):
        result = 0.0
        for i in forward_inputs: result += i
        return result
    
    def backward_calculation(forward_inputs, expected_output):
        forward_sum = 0.0
        for i in forward_inputs: forward_sum += i
        return [expected_output - (forward_sum - i) for i in forward_inputs]

class mul(ChainOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
        
    def __str__(self):
        return f"{self.__class__.__name__}({', '.join([str(x) for x in self.get_childrens()])})"

    def forward_calculation(forward_inputs):
        result = 1.0
        for i in forward_inputs: result *= i
        return result
    
    def backward_calculation(forward_inputs, expected_output):
        
        result = []
        
        forward_prod = 1.0
        for i in forward_inputs: forward_prod *= i
        
        for input in forward_inputs:
            
            backward_output = np.divide(expected_output * input,
                                        forward_prod,
                                        out = np.full_like(forward_prod, np.nan, dtype=float), 
                                        where = (forward_prod != 0))

            mask = ~np.isfinite(backward_output)
            backward_output[mask] = input[mask]
                
            result.append(backward_output)
        
        return result

class pow(BinaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
        
    def forward_calculation(forward_inputs):
        return forward_inputs[0] ** forward_inputs[1]

    def backward_calculation(forward_inputs, expected_output):
        
        base = forward_inputs[0]
        exponent = forward_inputs[1]
        y = expected_output
        
        #If base = 1, return 1 (1^exp = 1, always), else return the output
        exponent_expected = np.where(np.isclose(base, 1), 1, y)
        
        return [nif.pseudo_inverse_input_power_base(base, y, exponent), exponent_expected]

class sin(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        return np.sin(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_sin(forward_inputs[0], expected_output)]

class cos(UnaryOperationNode):
        
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        return np.cos(forward_inputs[0])

    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_cos(forward_inputs[0], expected_output)]

class tan(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.tan(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_tan(forward_inputs[0], expected_output)]

class exp(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)

    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.exp(forward_inputs[0])

    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.log(expected_output)]

class ln(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)

    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.log(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.exp(expected_output)]

class abs(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.abs(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_abs(forward_inputs[0], expected_output)]

class sinh(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.sinh(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.arcsinh(expected_output)]

class cosh(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.cosh(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_cosh(forward_inputs[0], expected_output)]

class tanh(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.tanh(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.arctanh(expected_output)]

