class StatisticalBox:
    
    def __init__(self, k, max_memory):
        
        self.__k = k
        self.__max_memory = max_memory
        
        self.__models = []
        
    def get_k(self):
        return self.__k
    
    def get_max_memory(self):
        return self.__max_memory

    def put_new_models(self, new_models):
        
        #If there is no limit about how many models hold, release all
        if(self.__k == float("inf")): return new_models
        
        #Sort models considering the statistical coefficient
        self.__models = sorted(self.__models + new_models, key = lambda x: -x.statistical_score)
        
        #Take the k best models
        result = self.__models[:self.__k]
        
        #Delete the k best models from the list, otherwise empty the list
        self.__models = self.__models[self.__k:]          if self.__k          < len(self.__models) else []
        
        #Delete the residual models (because the max_memory fixed exceed), otherwise do not touch the list
        self.__models = self.__models[:self.__max_memory] if self.__max_memory < len(self.__models) else self.__models
        
        #Return the k best models
        return result