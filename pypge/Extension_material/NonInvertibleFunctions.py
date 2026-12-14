import numpy as np

#General pseudo inverse non invertible for sinusoidal functions
def __pseudo_inverse_periodic_input(real_input, theta_base, second_candidate_func):
    
    with np.errstate(divide='ignore', invalid='ignore'):
    
        period = 2*np.pi
        
        cand_a = theta_base
        cand_b = second_candidate_func(theta_base)
        
        #Apply the modular operation near to point
        cand_a_shifted = real_input + (cand_a - real_input + period/2) % period - period/2
        cand_b_shifted = real_input + (cand_b - real_input + period/2) % period - period/2
        
        # Calculate distance from real_point
        dist_a = np.abs(cand_a_shifted - real_input)
        dist_b = np.abs(cand_b_shifted - real_input)
        
        return np.where(dist_a < dist_b, cand_a_shifted, cand_b_shifted)

#Sin pseudo inverse
def pseudo_inverse_input_sin(real_input, output):
    return __pseudo_inverse_periodic_input(real_input, np.arcsin(output), lambda t: np.pi - t)

#Cos pseudo inverse
def pseudo_inverse_input_cos(real_input, output):
    return __pseudo_inverse_periodic_input(real_input, np.arccos(output), lambda t: -t)

#Tan pseudo inverse
def pseudo_inverse_input_tan(real_input, output):
    return __pseudo_inverse_periodic_input(real_input, np.arctan(output), lambda t: t + np.pi)


def pseudo_inverse_input_power_base(real_input, output, exponent):
    
    with np.errstate(divide='ignore', invalid='ignore'):

       
        invertion = np.sign(output) * np.power(np.abs(output), 1.0 / exponent) #Because power has problem with negative number on base (lik power(-8, ...) = nan)
        invertion = np.where(np.isinf(invertion), np.nan, invertion)  # For convert: inf -> nan
        
        # If exponent is even integer x^b (b = 0, 2, 4, 6, 8, ...), invertion is not trivial
        # Result cannot be negative
        mask_even_exponent = np.isclose(np.abs(exponent) % 2, 0)
        invertion_abs = np.abs(invertion)
        result = np.where(mask_even_exponent & (real_input >= 0), np.where(output >= 0, invertion_abs, np.nan), invertion)
        result = np.where(mask_even_exponent & (real_input < 0), np.where(output >= 0, -invertion_abs, np.nan), result)
        
        # Elif exponent = 0: se output == 1 restituisce real_input, altrimenti np.nan
        mask_exponent_zero = np.isclose(exponent, 0)
        result = np.where(mask_exponent_zero, np.where(np.isclose(output, 1), real_input, np.nan), result)
        
        # Elif exponent = 1, return the output
        mask_exponent_one = np.isclose(exponent, 1)
        result = np.where(mask_exponent_one, output, result)
        
    return result



def pseudo_inverse_input_abs(real_input, output):
    output = np.where(output >= 0, output, np.nan)
    return np.where(real_input >= 0, output, -output)



def pseudo_inverse_input_cosh(real_input, output):
    with np.errstate(over='ignore'):
        output = np.where(output >= 1, output, np.nan)
        reverse = np.arccosh(output)
        return np.where (real_input >= 0, reverse, -reverse)