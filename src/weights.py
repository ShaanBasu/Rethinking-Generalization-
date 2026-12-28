
#Returns a list of (name, tensor) pairs for the five weight matrices in the CNN
def get_weight_layers(model):
    weights = []
    
    for name, p in model.named_parameters():
        if name.endswith(".weight"):
            weights.append((name, p.detach()))
            
    return weights

#This fucntion takes one weight tensor and returns it as a 2D matrix of shape (out x everything else)
def matrix_view(w):
    w_matrix = w.reshape(w.shape[0], -1)
    return w_matrix


#This function returns a dictionary mapping of each parameters name to an independent copy of its values.
def snapshot(model):
    snap = {}
    
    for name, p in model.named_parameters():
        snap[name] = p.detach().clone()
        
    return snap