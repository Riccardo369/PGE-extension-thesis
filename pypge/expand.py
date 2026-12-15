from __future__ import print_function
from __future__ import division

import sympy
import numpy as np
sympy.init_printing(use_unicode=True)

from itertools import (
	combinations as combos_woutR, 
	combinations_with_replacement as combos_withR
)

from pypge import filters
from pypge import model
from pypge.Extension_material import utils
from pypge.Extension_material import Operations as op


BASIC_BASE = [sympy.exp, sympy.cos, sympy.sin]
BASIC_MISC = [sympy.Abs, sympy.sqrt, sympy.log, sympy.exp]
BASIC_TRIG = [sympy.cos, sympy.sin, sympy.tan]
HYPER_TRIG = [sympy.cosh, sympy.sinh, sympy.tanh]

C = sympy.symbols('C')



def map_names_to_funcs(names):
    
    oper_dict = {
        "sqrt": sympy.sqrt,
        "abs":  sympy.Abs,
        "sin":  sympy.sin,
        "cos":  sympy.cos,
        "tan":  sympy.tan,
        "exp":  sympy.exp,
        "log":  sympy.log,
        "sinh": sympy.sinh,
        "cosh": sympy.cosh,
        "tanh": sympy.tanh,
    }

    funcs = []

    for name in names:
        
        if name in oper_dict: funcs.append(oper_dict[name])
            
        #if name ==   "sqrt": funcs.append(sympy.sqrt)
		#elif name == "abs":  funcs.append(sympy.Abs) 
		#elif name == "sin":  funcs.append(sympy.sin) 
		#elif name == "cos":  funcs.append(sympy.cos) 
		#elif name == "tan":  funcs.append(sympy.tan) 
		#elif name == "exp":  funcs.append(sympy.exp) 
		#elif name == "log":  funcs.append(sympy.log) 
		#elif name == "sinh": funcs.append(sympy.sinh)
		#elif name == "cosh": funcs.append(sympy.cosh)
		#elif name == "tanh": funcs.append(sympy.tanh)
            
        else: raise ValueError(f"Unknown function name: {name}")

    return funcs




#COSA SONO? Perchè a quanto pare sono le basi per le sostituzioni delle operazioni di sostituzione aggiunta:
  
#BASI usate da _var_sub:
#var_sub_terms
#var_sub_dep_terms
#var_sub_lim_terms
#var_sub_dep_lim_terms

#Derivano da:

#wout_c_xs2_muls
#wout_c_xs3_muls
#wout_c_func_exprs
#add_terms

#------------------------------------------------------

#BASI usate da _add_extend:
#add_extend_terms
#add_extend_lim_terms

#Derivano da:

#with_c_xs1_muls
#with_c_func_exprs
#with_c_xs2_muls
#cross

#------------------------------------------------------

#BASI usate da _mul_extend / _add_extend_top_level:
#mul_extend_terms
#mul_extend_lim_terms

#Derivano da:

#wout_c_xs1_muls
#wout_c_func_exprs
#wout_c_xs2_muls
#cross

#------------------------------------------------------

#wout_c_xs1_muls
#wout_c_xs2_muls
#wout_c_xs3_muls
#wout_c_func_exprs
#with_c_xs1_muls
#with_c_xs2_muls
#with_c_func_exprs

#add_terms
#cross




class Grower:

	def __init__(self,xs, funcs, **kwargs):
	
		# if only one variable, turn into list
		if type(xs) is sympy.Symbol:
			xs = [xs]
	
		self.xs = xs
		self.funcs = funcs

		# policy configs
		self.func_level = "linear"     # [linear,nonlin]
		self.init_level = "low"     # [low,med,high]
		self.add_xtop = False
		self.shrinker = False
		self.limiting_depth = 4
		self.grow_filter = False

		# do grow_level this way so we can override the individual ones if we want
		self.grow_level = kwargs.get("grow_level", "low")   # [low,med,high]
		self.subs_level = self.grow_level     				# [low,med,high]
		self.adds_level = self.grow_level               	# [low,med,high]
		self.muls_level = self.grow_level               	# [low,med,high]

				# override with kwargs
		# --------------------
		for key, value in kwargs.items():
			# print (key, value)
			setattr(self, key, value)
		# --------------------

		print("xs: ", self.xs)
		print("funcs: ", self.funcs)
		print("func_lvl:", self.func_level)
		print("init_lvl:", self.init_level)
		print("grow_lvl:", self.grow_level)
		print("subs_lvl:", self.subs_level)
		print("adds_lvl:", self.adds_level)
		print("muls_lvl:", self.muls_level)
		print("add_xtop:", self.add_xtop)
		print("shrinker:", self.shrinker)
		print("limdepth:", self.limiting_depth)

		self.xs_pow1 = [x**(n*(p+1)) for p in range(1) for n in [-1,1] for x in xs]
		self.xs_pow2 = [x**(n*(p+1)) for p in range(2) for n in [-1,1] for x in xs]
		self.xs_pow3 = [x**(n*(p+1)) for p in range(3) for n in [-1,1] for x in xs]
		self.xs_pow4 = [x**(n*(p+1)) for p in range(4) for n in [-1,1] for x in xs]

		# print("xs_pow1:", self.xs_pow1)
		# print("xs_pow2:", self.xs_pow2)
		# print("xs_pow3:", self.xs_pow3)
		# print("xs_pow4:", self.xs_pow4)


		self.wout_c_xs1_muls = [ x for x in self.xs_pow1 ]
		self.wout_c_xs2_muls = [ tpl[0] * tpl[1] for tpl in combos_withR(self.xs_pow1, 2)] + self.wout_c_xs1_muls
		self.wout_c_xs3_muls = [ tpl[0] * tpl[1] * tpl[2] for tpl in combos_withR(self.xs_pow1, 3)] + self.wout_c_xs2_muls
		self.wout_c_xs4_muls = [ tpl[0] * tpl[1] * tpl[2] * tpl[3] for tpl in combos_withR(self.xs_pow1, 4)] + self.wout_c_xs3_muls

		self.wout_c_xs3_muls = self._uniquify(self.wout_c_xs3_muls)

		self.with_c_xs1_muls = [ C * m for m in self.wout_c_xs1_muls ]
		self.with_c_xs2_muls = [ C * m for m in self.wout_c_xs2_muls ]
		self.with_c_xs3_muls = [ C * m for m in self.wout_c_xs3_muls ]
		self.with_c_xs4_muls = [ C * m for m in self.wout_c_xs4_muls ]

		# print("wout_c_xs1_muls", self.wout_c_xs1_muls)
		# print("wout_c_xs2_muls", self.wout_c_xs2_muls)
		# print("wout_c_xs3_muls", self.wout_c_xs3_muls)
		# print("wout_c_xs4_muls", self.wout_c_xs4_muls)
		# print("with_c_xs1_muls", self.with_c_xs1_muls)
		# print("with_c_xs2_muls", self.with_c_xs2_muls)
		# print("with_c_xs3_muls", self.with_c_xs3_muls)
		# print("with_c_xs4_muls", self.with_c_xs4_muls)
		
		self.wout_c_linear_funcs = []
		self.wout_c_nonlin_funcs = []
		self.with_c_linear_funcs = []
		self.with_c_nonlin_funcs = []
		if funcs is not None:
			self.wout_c_linear_funcs = [ f(x) for f in funcs for x in self.wout_c_xs1_muls]
			self.wout_c_nonlin_funcs = [ f(C*x+C) for f in funcs for x in self.wout_c_xs1_muls]
			self.with_c_linear_funcs = [ C*f(x) for f in funcs for x in self.wout_c_xs1_muls]
			self.with_c_nonlin_funcs = [ C*f(C*x+C) for f in funcs for x in self.wout_c_xs1_muls]

		# print("wout_c_linear_funcs", self.wout_c_linear_funcs)
		# print("wout_c_nonlin_funcs", self.wout_c_nonlin_funcs)
		# print("with_c_linear_funcs", self.with_c_linear_funcs)
		# print("with_c_nonlin_funcs", self.with_c_nonlin_funcs)

		self.with_c_func_exprs = []
		self.wout_c_func_exprs = []
		if self.func_level == "linear":
			self.with_c_func_exprs = self.with_c_linear_funcs + [ f**(-1) for f in self.with_c_linear_funcs ]
			self.wout_c_func_exprs = self.wout_c_linear_funcs + [ f**(-1) for f in self.wout_c_linear_funcs ]
		elif self.func_level in ["nonlin", "nonlinear"]:
			self.with_c_func_exprs = self.with_c_nonlin_funcs + [ f**(-1) for f in self.with_c_nonlin_funcs ]
			self.wout_c_func_exprs = self.wout_c_nonlin_funcs + [ f**(-1) for f in self.wout_c_nonlin_funcs ]
		else:
			print("UNKNOWN FUNC_LEVEL!!")
			return

		self.init_var_subs()
		self.init_add_extends()
		self.init_mul_extends()

	def first_exprs(self):
		
		mul_exprs = []
		if self.init_level == "low":
			if len(self.xs) > 3:
				mul_exprs = self.with_c_xs1_muls
			else:
				mul_exprs = self.with_c_xs2_muls
		elif self.init_level == "med":
			if len(self.xs) > 3:
				mul_exprs = self.with_c_xs1_muls + self.with_c_func_exprs
			elif len(self.xs) > 1:
				mul_exprs = self.with_c_xs2_muls + self.with_c_func_exprs
			else:
				mul_exprs = self.with_c_xs3_muls + self.with_c_func_exprs
		elif self.init_level == "high":
			if len(self.xs) > 3:
				mul_exprs = self.with_c_xs2_muls + self.with_c_func_exprs
			elif len(self.xs) > 1:
				mul_exprs = self.with_c_xs3_muls + self.with_c_func_exprs
			else:
				mul_exprs = self.with_c_xs4_muls + self.with_c_func_exprs
		else:
			print("UNKNOWN INIT_LEVEL!!")
			return

		print("mul_exprs: ", len(mul_exprs), mul_exprs)

		mid_exprs = mul_exprs
		print("mid_exprs: ", len(mid_exprs))
		add_exprs = [ tpl[0] + tpl[1] for tpl in combos_woutR(mid_exprs, 2)]
		if self.init_level == "high":
			add_exprs += [ tpl[0] + tpl[1] + tpl[2] for tpl in combos_woutR(mid_exprs, 3)]
		print("add_exprs: ", len(add_exprs))

		exprs_set = mid_exprs + add_exprs + self.with_c_func_exprs
		print("exprs_set: ", len(exprs_set))

		# always add the plus C
		plus_C_exprs = [ sympy.Add( expr, C ) for expr in exprs_set]
		ret_exprs = exprs_set + plus_C_exprs
		print("ret_exprs", len(ret_exprs))

		## UNIQUIFY THE RESULTS
		ret_exprs = self._uniquify(ret_exprs)

		models = [model.Model(e, xs=self.xs) for e in ret_exprs]
		for m in models:
			m.gen_relation = "first_gen"
			m.parent_id = -1
			m.statistical_score = 1        #Set statistical score = 1 for each start expression

		return models


 
	#add_extend_terms
	#add_extend_lim_terms
 
	#mul_extend_terms
	#mul_extend_lim_terms
 

	def init_var_subs(self):

		add_terms = [ C*x+C for x in self.xs ]

		# DO + SOMETHING ? HERE = (.)(.)
		self.var_sub_dep_lim_terms = self.wout_c_xs2_muls
		self.var_sub_dep_terms = self.var_sub_dep_lim_terms + self.wout_c_func_exprs

		if self.subs_level == "low":
			self.var_sub_lim_terms = self.wout_c_xs2_muls
			self.var_sub_terms = self.var_sub_lim_terms + self.wout_c_func_exprs

		elif self.subs_level == "med":
			self.var_sub_lim_terms = self.wout_c_xs2_muls + add_terms
			self.var_sub_terms = self.var_sub_lim_terms + self.wout_c_func_exprs

		elif self.subs_level == "high":
			self.var_sub_dep_lim_terms += add_terms
			self.var_sub_dep_terms += add_terms
			self.var_sub_lim_terms = self.wout_c_xs3_muls + add_terms
			self.var_sub_terms = self.var_sub_lim_terms + self.wout_c_func_exprs

		else:
			print("UNKNOWN SUBS_LEVEL!!")

		self.var_sub_terms = self._uniquify(self.var_sub_terms)
		self.var_sub_lim_terms = self._uniquify(self.var_sub_lim_terms)


	def init_add_extends(self):

		if self.adds_level == "low":
			self.add_extend_lim_terms = self.with_c_xs1_muls
			self.add_extend_terms = self.with_c_xs1_muls + self.with_c_func_exprs
		elif self.adds_level == "med":
			self.add_extend_lim_terms = self.with_c_xs2_muls
			self.add_extend_terms = self.with_c_xs2_muls + self.with_c_func_exprs
		elif self.adds_level == "high":
			self.add_extend_lim_terms = self.with_c_xs2_muls
			cross = [x*f for f in self.with_c_func_exprs for x in self.with_c_xs1_muls]
			self.add_extend_terms = self.with_c_xs2_muls + self.with_c_func_exprs + cross
		else:
			print("UNKNOWN EXTEND_LEVEL!!")

		self.add_extend_terms = self._uniquify(self.add_extend_terms)
		self.add_extend_lim_terms = self._uniquify(self.add_extend_lim_terms)

	def init_mul_extends(self):     

		if self.muls_level == "low":
			self.mul_extend_lim_terms = self.wout_c_xs1_muls
			self.mul_extend_terms = self.wout_c_xs1_muls + self.wout_c_func_exprs
		elif self.muls_level == "med":
			self.mul_extend_lim_terms = self.wout_c_xs2_muls
			self.mul_extend_terms = self.wout_c_xs2_muls + self.wout_c_func_exprs
		elif self.muls_level == "high":
			self.mul_extend_lim_terms = self.wout_c_xs2_muls
			cross = [x*f for f in self.wout_c_func_exprs for x in self.wout_c_xs1_muls]
			self.mul_extend_terms = self.wout_c_xs2_muls + self.wout_c_func_exprs + cross
		else:
			print("UNKNOWN EXTEND_LEVEL!!")

		self.mul_extend_terms = self._uniquify(self.mul_extend_terms)
		self.mul_extend_lim_terms = self._uniquify(self.mul_extend_lim_terms)


	def set_invertible_tree_constants(self, node):
		for c in node.get_childrens(): self.set_invertible_tree_constants(c)
		if(isinstance(node, op.Leaf) and node.get_name() == "C"): node.set_name(1)
		return node


	#SISTEMARE:
 	#applicare i calcoli dei coefficienti alle varie estensioni.
	#portare verso su i vari coefficienti da ogni metodo ricorsivo
	#sistemare gli agganci score - espressione
	def grow(self, M, X_train_dict, Y_train):

		#Create the invertible tree copy
		invertible_tree = self.set_invertible_tree_constants(utils.convert_sympy_to_invertible_nodes(M.orig))
  
		#Calculate forward and backward
		target_len = len(Y_train)
		invertible_tree.forward_calculation_memory_sub_tree(X_train_dict, target_len).backward_calculation_memory_sub_tree(Y_train, target_len)
    
		#Aggiungere i coefficienti statistici (con coppie (expr - statistical score)). DA CAPIRE COME FUNZIONANO
		#Tutte e 3 sono ricorsive
		#Partono da più sostituzioni, poi a ritroso, aggiungono tutte le diramazioni che provengono da quelle sostituzioni / aggiunte
		var_expands = self._var_sub(   M.orig, invertible_tree, X_train_dict, target_len)  #Sostituisce sulle variabili foglie
		add_expands = self._add_extend(M.orig, invertible_tree, X_train_dict, target_len)  #Aggiunge alle catene di Add
		mul_expands = self._mul_extend(M.orig, invertible_tree, X_train_dict, target_len)  #Aggiunge alle catene di Mul

		#Add or delete the C constant
		#Passare su questi modelli l' espressione e statistical score (fare copia ed incolla dello statistical score)
		var_expands_C = [ (self._toggle_plus_C(e), score) for e, score in var_expands ]
		add_expands_C = [ (self._toggle_plus_C(e), score) for e, score in add_expands ]
		mul_expands_C = [ (self._toggle_plus_C(e), score) for e, score in mul_expands ]

		#Delete the duplicate expressions
		var_expands = self._statistical_uniquify(var_expands + var_expands_C)
		add_expands = self._statistical_uniquify(add_expands + add_expands_C)
		mul_expands = self._statistical_uniquify(mul_expands + mul_expands_C)
  
	
		#Per ogni espressione che ha un Add come radice, si estrae e calcola dei nuovi termini, poi ogni termine lo aggiunge all add che si trova già alla radice
		#è più facile fare un chatterjee tra ogni termine da aggiungere e il vettore atteso del nuovo slot
		add_biggers = []
		if self.add_xtop:
			
			#Aggiungere i coefficienti statistici (con coppie (expr - statistical score))
			add_biggers = self._add_extend_top_level(M.orig, invertible_tree, X_train_dict, target_len)

			#Passare su questi modelli l' espressione e statistical score (fare copia ed incolla dello statistical score)
			add_biggers_C = [ (self._toggle_plus_C(e), score) for e, score in add_biggers ]
			add_biggers = self._statistical_uniquify(add_biggers + add_biggers_C)


		#Remove each children (of Add chain) at a time. Qui, bisogna capire come fare il coefficiente statistico, perchè stiamo togliendo, non stiamo nè sostituendo,
		#e nè aggiungendo un termine. C'è bisogno di un coefficiente statistico che ti dica: quanto sia conveniente togliere un figlio.
		#Conviene fare chatterjee, ma capire come farlo (magari facendo il valore atteso dello slot vuoto, e quello del nuovo elemento ma con segno invertito?).
		#Per le sostituzioni, si può fare la differenza tra quello vecchio e quello nuovo, quella differenza metterla in negativo, e fare chatterjee tra quella ed 
		#il vettore atteso del nuovo slot.
		#Fa da solo la ricorsione sugl' alberi.
	
		shrunk = []
		if self.shrinker:
			shrunk = self._shrinker(M.orig, invertible_tree, X_train_dict, target_len)


		#I MODELLI VENGONO DICHIARATI SOLO QUI, PRIMA SONO TUTTE ESPRESSIONI SYMPY LIBERE
		
		var_models = [model.Model(e,  p_id=M.id, reln="var_xpnd", stat_score = score)  for e, score in var_expands if e != C]
		big_models = [model.Model(e,  p_id=M.id, reln="add_bigr", stat_score = score)  for e, score in add_biggers if e != C]
		add_models = [model.Model(e,  p_id=M.id, reln="add_xpnd", stat_score = score)  for e, score in add_expands if e != C]
		mul_models = [model.Model(e,  p_id=M.id, reln="mul_xpnd", stat_score = score)  for e, score in mul_expands if e != C]
		shrunk_models = [model.Model(e, p_id=M.id, reln="shrunk", stat_score = score) for e, score in shrunk if e != C]
  
		models = var_models + big_models + add_models + mul_models + shrunk_models
		return models


	def eval_sympy_expr(self, vs, X_dict, target_len):

		# 3. Calcola il vettore risultato (sopprimendo warning per NaN/Inf da log(-1) o /0)
		with np.errstate(all="ignore"):
			res = sympy.lambdify(list(X_dict.keys()), vs.subs("C", 1.0), modules="numpy")(**X_dict)

		# 4. Se vs_num era una costante pura (es. "1"), lambdify restituisce uno scalare:
		# trasformalo in un array 1D lungo quanto il dataset
		if np.ndim(res) == 0: res = np.full(target_len, float(res))

		return np.asarray(res, dtype=float)



	def chain_node_expected_new_slot(self, node, target_len):
     
		#Create the hypothetical input of new slot
		input_new_slot = np.array([1 if isinstance(node, op.mul) else 0]*target_len)
  
		#Calculate all backwards (adding the new slot like  first child hypothetically)
		backwards = type(node).backward_calculation([input_new_slot] + [x.get_memory("forward") for x in node.get_childrens()], node.get_memory("backward"))
  
		#Take backwards of new slot
		return backwards[0]



	def _var_sub(self, expr, invertible_expr, X_train_dict, target_len, limit_sub=False, depth=1):
     
		new_exprs = []
  
		# only worry about non-atoms, cause we have to replace args
		if not expr.is_Atom:
      
			# make a list of args to this non-atom
			# each member of the list is the original expr's args with one substitution made
			args_sets = []
   
			for i, e, c in zip(range(len(expr.args)), expr.args, invertible_expr.get_childrens()):
       
				# if the current arg is also a non-atom, then recursion!
				if not e.is_Atom:
        
					## check to see if we are in some function besides ADD or MUL
					## if so, limit what we substitute
					lim_sub = limit_sub or not (e.is_Add or e.is_Mul)
     
					# for each expr returned, we need to clone the current args
					# and make the substitution, sorta like flattening?
					ee = self._var_sub(e, c, X_train_dict, target_len, lim_sub, depth=depth+1)

					if len(ee) > 0:
         
						# We made a substitution(s) on a variable down this branch!!
						print(len(expr.args))
						args_map = set(expr.args)

						#fare le copie dove si sostituisce il figlio e (nella posizione i) con ogni estensione
						#Essendo che da giù porta delle modifiche, fare la sostituzione con le modifiche da sotto, è anch' essa una modifica.
      
						for vs, score in ee:
          
							if self.grow_filter == True and expr.is_Add and vs in args_map: continue
       
							# clone current args
							cloned_args = list(expr.args)

							# replace this term in each
							cloned_args[i] = vs

							# append to the args_sets
							args_sets.append((cloned_args, score))

				#If e is a variable
				elif e in self.xs:
        
					node_expectation = c.get_memory("backward")
        
					## Lets make a variable substitution !!
					## First, whats the context? what are we going to substitute?
					sub_terms = None
     
		 
					if depth >= self.limiting_depth:     sub_terms = self.var_sub_dep_terms
					else:                                sub_terms = self.var_sub_terms
     
					if limit_sub:
						if depth >= self.limiting_depth: sub_terms = self.var_sub_dep_lim_terms
						else:                            sub_terms = self.var_sub_lim_terms

					# loop over sub_terms, subing for and create new arg sets
     
					#Per ogni sostituzione di vs nella posizione di e, bisogna CALCOLARE COEFFICIENTE STATISTICO.
					#CALCOLO EFFETTIVO: SOSTITUZIONE DI UN ELEMENTO CON DEI CANDIDATI
					for vs in sub_terms:
         
						# if self.grow_filter == True and expr.is_Add and vs in expr.args:
						# 	continue
						# clone current args
						cloned_args = list(expr.args)
      
						# replace this term in each
						cloned_args[i] = vs
      
						score = utils.scaled_abs_chatterjee_coefficient(self.eval_sympy_expr(vs, X_train_dict, target_len), node_expectation)

						# append to the args_sets
						args_sets.append((cloned_args, score))
      
				else:
					# we don't have to do anything, probably?
					# coefficients?
					pass

			# finally, create all of the clones at the current level of recursion
			#Qua, aggiungere anche i coefficienti statistici appena calcolati
			for args, score in args_sets:
				args = tuple(args)
				tmp = expr.func(*args)
				new_exprs.append((tmp, score))

		ret_exprs = self._statistical_uniquify(new_exprs)
  
		return ret_exprs

	

	def _add_extend_top_level(self, expr, invertible_expr, X_train_dict, target_len):
		"""
		this only extends a top-level addition, but in a more complex way with _mul_extend. NO recursion!
		For each term in the addition, we do all possible mul_expands, and then append to the full Add.
		This will likely create lots of duplicate, need to check on simplification, or at least grouping terms
		"""
		if expr.is_Add:
      
			#Aggiungi tutti i nuovi termini
			new_terms = []

			for e in expr.args:
				if e.is_Mul:    
					for term in self.mul_extend_terms:
						cloned_args = list(e.args)
						cloned_args.append(term)
						new_mul = e.func(*cloned_args)
						new_terms.append(new_mul)

			#Per ogni termine, lo aggiungi all' addizione che si trova in testa
			new_exprs = []
			print(len(expr.args))
			args_map = set(expr.args)
   
			node_expectation = self.chain_node_expected_new_slot(invertible_expr, target_len)
   
			#CALCOLO EFFETTIVO: SOSTITUZIONE DI UN ELEMENTO ALLO SLOT VUOTO
			for term in new_terms:
				if self.grow_filter == True and term in args_map: continue
    
				cloned_args = list(expr.args)
				cloned_args.append(term)
    
				score = utils.scaled_abs_chatterjee_coefficient(self.eval_sympy_expr(term, X_train_dict, target_len), node_expectation)
    
				bigger_add = expr.func(*cloned_args)
				new_exprs.append((bigger_add, score))

			ret_exprs = self._statistical_uniquify(new_exprs)
			return ret_exprs

		else: return []

	
	#Questo metodo non fa solo
	def _shrinker(self, expr, invertible_expr, X_train_dict, target_len):
		"""
		this modifies an addition, by removing one term at a time
		"""

		if expr.is_Atom:
			return []

		ret_exprs = []
		new_exprs = []

		# handle this being add  (MUL easy by adding 'or expr.is_Mul') [might want to track separately though]
		#CALCOLO EFFETTIVO: SOSTITUZIONE DI UN ELEMENTO CON UNO SLOT VUOTO (CONSIDERANDO GLI ELEMENTI DA INSERIRE COME IL NEGATIVO DI QUELLI INSERITI)
		if expr.is_Add:
      
			node_expectation = self.chain_node_expected_new_slot(invertible_expr, target_len)
      
			for i,e in enumerate(expr.args):
       
				cloned_args = list(expr.args)
				del cloned_args[i]
				smaller_add = expr.func(*cloned_args)

				score = utils.scaled_abs_chatterjee_coefficient(-self.eval_sympy_expr(e, X_train_dict, target_len), node_expectation)
				new_exprs.append((smaller_add, score))
		
		# recursive case
		args_sets = []
  
		for i, e, c in zip(range(len(expr.args)), expr.args, invertible_expr.get_childrens()):
			if not e.is_Atom:
				ee = self._shrinker(e, c, X_train_dict, target_len)
				if len(ee) > 0:
					# We made a removal(s) on an addition down this branch!!
					print(len(expr.args))
					args_map = set(expr.args)
     
					for vs, score in ee:
         
						if self.grow_filter == True and expr.is_Add and vs in args_map: continue
   
						# clone current args
						cloned_args = list(expr.args)
      
						# replace this term in each
						cloned_args[i] = vs
      
						# append to the args_sets
						args_sets.append((cloned_args, score))

		# finally, create all of the clones at the current level of recursion
		for args, score in args_sets:
			args = tuple(args)
			tmp = expr.func(*args)
			new_exprs.append((tmp, score))


		ret_exprs = self._statistical_uniquify(new_exprs)
		return ret_exprs




	def _add_extend(self, expr, invertible_expr, X_train_dict, target_len, limit_sub=False):
     
		new_exprs = []
  
		# only worry about non-atoms, cause we extend args
		if not expr.is_Atom:
      
			args_sets = []
			# however we have 2 cases here (as opposed to _var_sub)
			# 1. extend this expression if it's an Add
   
			if expr.is_Add:
				sub_terms = self.add_extend_terms
    
				if limit_sub:
					sub_terms = self.add_extend_lim_terms
     
				print(len(expr.args))
				args_map = set(expr.args)
    
				node_expectation = self.chain_node_expected_new_slot(invertible_expr, target_len)
    
				#Qui si aggiunge un termine in più, lungo una catena Add
    			#Per ogni aggiunta sulla catena di Add, bisogna CALCOLARE COEFFICIENTE STATISTICO.
				#CALCOLO EFFETTIVO: SOSTITUZIONE DI UN ELEMENTO NELLO SLOT VUOTO
				for term in sub_terms:
        
					# has_match skips extending an add with a term that is already present 
					if self.grow_filter == True and term in args_map: continue
     
					score = utils.scaled_abs_chatterjee_coefficient(self.eval_sympy_expr(term, X_train_dict, target_len), node_expectation)
					
					cloned_args = list(expr.args)
					cloned_args.append(term)
					args_sets.append((cloned_args, score))

			# 2. do the recursion
			for i, e, c in zip(range(len(expr.args)), expr.args, invertible_expr.get_childrens()):
       
				if not e.is_Atom:
        
					lim_sub = limit_sub or not (e.is_Add or e.is_Mul)
     
					ee = self._add_extend(e, c, X_train_dict, target_len, limit_sub=lim_sub)
     
					if len(ee) > 0:
         
						# We made a substitution(s) on a variable down this branch!!
						print(len(expr.args))
						args_map = set(expr.args)

						#fare le copie dove si sostituisce il figlio e (nella posizione i) con ogni estensione
						for vs, score in ee:
          
							if self.grow_filter == True and expr.is_Add and vs in args_map: continue
       
							# clone current args
							cloned_args = list(expr.args)
       
							# replace this term in each
							cloned_args[i] = vs
       
							# append to the args_sets
							args_sets.append((cloned_args, score))

			# finally, create all of the clones at the current level of recursion
			for args, score in args_sets:
				args = tuple(args)
				tmp = expr.func(*args)
				new_exprs.append((tmp, score))

		ret_exprs = self._statistical_uniquify(new_exprs)
		return ret_exprs



	def _mul_extend(self, expr, invertible_expr, X_train_dict, target_len, limit_sub=False):
     
		new_exprs = []
  
		# only worry about non-atoms, cause we extend args
		if not expr.is_Atom:
      
			args_sets = []
   
			# however we have 2 cases here (as opposed to _var_sub)
			# 1. extend this expression if it's a Mul
			if expr.is_Mul:
       
				sub_terms = self.mul_extend_terms
    
				node_expectation = self.chain_node_expected_new_slot(invertible_expr, target_len)
    
				if limit_sub: sub_terms = self.mul_extend_lim_terms

				#Qui si aggiunge un termine in più, lungo una catena Mul
				for term in sub_terms:
					cloned_args = list(expr.args)
					cloned_args.append(term)
					
					score = utils.scaled_abs_chatterjee_coefficient(self.eval_sympy_expr(term, X_train_dict, target_len), node_expectation)

					args_sets.append((cloned_args, score))

			# 2. do the recursion
			for i, e, c in zip(range(len(expr.args)), expr.args, invertible_expr.get_childrens()):
       
				if not e.is_Atom:
        
					lim_sub = limit_sub or not (e.is_Add or e.is_Mul)
					ee = self._mul_extend(e, c, X_train_dict, target_len, limit_sub=lim_sub)
     
					if len(ee) > 0:
         
						# We made a substitution(s) on a variable down this branch!!
						print(len(expr.args))
						args_map = set(expr.args)

						#fare le copie dove si sostituisce il figlio e (nella posizione i) con ogni estensione
						#Per ogni aggiunta sulla catena di Mul, bisogna CALCOLARE COEFFICIENTE STATISTICO.
						#CALCOLO EFFETTIVO: SOSTITUZIONE DI UN ELEMENTO ALLO SLOT VUOTO
						for vs, score in ee:
          
							if self.grow_filter == True and expr.is_Add and vs in args_map: continue
       
							# clone current args
							cloned_args = list(expr.args)
       
							# replace this term in each
							cloned_args[i] = vs
       
							# append to the args_sets
							args_sets.append((cloned_args, score))


			# finally, create all of the clones at the current level of recursion
			for args, score in args_sets:
				args = tuple(args)
				tmp = expr.func(*args)
				new_exprs.append((tmp, score))

		
		ret_exprs = self._statistical_uniquify(new_exprs)
		return ret_exprs



	#MODIFICARE PER FARE IN MODO CHE SI ADATTI ALLE COPPIE (expr - statistical score)
	def _uniquify(self, exprs):
		## UNIQUIFY THE RESULTS
		pass_set = set()
		for p in exprs:
			s = p.evalf()
			pass_set.add(s)
		return list(pass_set)

	def _statistical_uniquify(self, couples):
		 
		scores = {}
		for p, score in couples:
		
			s = p.evalf()
			if(s not in scores.keys()): scores[s] = []
			scores[s].append(score)
	
		return [(k, max(scores[k])) for k in scores.keys()]


	#If c constant is present, delete it
	#Otherwise adding it
	def _toggle_plus_C(self, expr):
		if expr.is_Add:
			hasC = False
			for e in expr.args:
				if e == C:
					hasC = True
					break
			if not hasC:
				return expr + C
			else:
				args = [e for e in expr.args if e != C]
				args = tuple(args)
				return expr.func(*args)
		else:
			return sympy.Add(expr, C)





