# Project 1: Numerical Differentiation and Applications 

The purpose of this wiki page is to introduce different approaches to compute the derivative and describe their applications to some specific problems. 
In particular, we will be discussing the following: 
1. Finite Difference 
2. Complex Step Derivative 
3. Cauchy Integral Formula 
 
## Definition of the Derivative 
Let's recall the definition of the derivative in terms of limits:  

The derivative of a function f at a point x is the limit 


![definition 1](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%5Cfrac%7Bf%28x&plus;h%29-f%28x%29%7D%7Bh%7D) 
The problem here is that numerically, h cannot be infinitesimal, so we need a finite approximation also known as forward difference formula. 

### Finite Difference Formulas 

The approximation of derivatives by finite differences plays a central role in finite difference methods for the numerical solution of differential equations, especially boundary value problems. 

There are three basic types of finite differences:  
* Forward Difference  

  ![forward difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x&plus;h%29-f%28x%29%7D%7Bh%7D) 

We can use Taylor Series Expansion to derive the Forward Differences Method:  




* Backward Difference  

  ![backward difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x%29-f%28x-h%29%7D%7Bh%7D) 

* Central Difference  
 
  ![central difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x&plus;h/2%29-f%28x-h/2%29%7D%7Bh%7D) 
> For example, let's write a code to calculate the forward difference which is used most commonly: 
 
    import numpy as np   
    import matplotlib.pyplt as plt
    



### Complex Step Derivative 

The advantages of the complex-step approximation approach over a standard finite difference include: 1)
the Jacobian approximation is not subject to subtractive cancellations inherent in roundoff errors, 2) it can
be used on discontinuous functions, and 3) it is easy to implement in a black-box manner, thereby making
applicable to general nonlinear functions. 

### Cauchy Integral Formula 