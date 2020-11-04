# Project 1: Numerical Differentiation and Applications 

The purpose of this wiki page is to introduce different approaches to compute the derivative and describe their applications to some specific problems. 
In particular, we will be discussing the following: 
1. Finite Difference 
2. Complex Step Derivative 
3. Cauchy Integral Formula 
 
## Definition of the Derivative 
The derivative of a function y = f(x) is a measure of how y changes with respect to x and is denoted as f'(x) or df/dx. 

Let's recall the definition of the derivative in terms of limits:  

The derivative of a function f at a point x is the limit 


![definition 1](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%5Cfrac%7Bf%28x&plus;h%29-f%28x%29%7D%7Bh%7D) 

The problem here is that numerically, h cannot be infinitesimal, so we need a finite approximation also known as finite difference formula. 

### Finite Difference Formulas 

There are three basic types of finite differences:  
* Forward Difference  

  ![forward difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x&plus;h%29-f%28x%29%7D%7Bh%7D) 


* Backward Difference  

  ![backward difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x%29-f%28x-h%29%7D%7Bh%7D) 

* Central Difference  
 
  ![central difference](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%20%5Cfrac%7Bf%28x&plus;h/2%29-f%28x-h/2%29%7D%7Bh%7D) 

For example, let's write a code to calculate the finite difference formulas and compare them to the what we should get theoretically: 
 ```python
#Let's plot the derivative of a function -x**4 + 4*x**3 + 2 with domain [0,3] letting the step size h= 0.5 using all of the finite difference methods

import numpy as np 
import matplotlib.pyplot as plt

#define the function and parameters
f = lambda x: -x**4 + 4*x**3 + 2
df = lambda x: -4*x**3 + 12*x**2 #manually took derivative of f 
h = 0.5

#draw the plots
x = np.linspace(0,3,100) #Use 100 points
plt.plot(x,df(x),"k")
# Forward difference  
dff1 = ((f(x+h) - f(x))/h)
plt.plot(x,dff1,'--r')
# Backward difference 
dff2 = (f(x) - f(x-h))/h
plt.plot(x,dff2, '--b')
# Central difference
dff3 = (f(x+h) - f(x-h))/(2*h)
plt.plot(x,dff3,'--g')

plt.xlabel('x')
plt.ylabel('f(x)') 
plt.legend(["theoretical f '(x)","Forward difference","Backward difference","Central difference"])
plt.grid()
plt.show()


```   
![](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/download.png?raw=true) 

Notice that the central difference matches the curve for the theoretical derivative the best. Also, notice that as we decrease the step size h, as h-->0, the numerical solutions get closer to the analytical solutions and we get more accurate results. 

Similarly, we can use the finite differences method to approximate second derivatives and even partial derivatives. That's why the approximation of derivatives by finite differences is important for solving differential equations numerically, especially boundary value problems. 

But there is one problem... As we can see, there is some error when using these methods. 
The question becomes: How can we obtain more accurate results for our numerical calculations? 
We know that decreasing the step size helps, as well as  

The Forward Differences method can be derived using a Taylor Series Expansion. 

Consider the Taylor expansion of f(x) about x: 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20%5Csmall%20f%27%28x%29%20%3D%20%5Cfrac%7Bf%28x&plus;h%29%20-%20f%28x%29%7D%7Bh%7D%20-%20%5Cfrac%7Bh%7D%7B2%7D%20f%27%27%28x%29%20-%20%5Cfrac%7Bh%5E2%7D%7B6%7D%20f%27%27%27%28x%29%20&plus;%20...)
### Complex Step Derivative 

The Complex Step formula can be used to calculate first-order derivatives and gives a better result. 
It can be obtained from adding a complex step ih to the Taylor series expansion. 
The result is the following:  

 

Now, let's compare the Complex Step method with the Finite Difference Method: 


The advantages of the complex-step approximation approach over a standard finite difference include: 1)
the Jacobian approximation is not subject to subtractive cancellations inherent in roundoff errors, 2) it can
be used on discontinuous functions, and 3) it is easy to implement in a black-box manner, thereby making
applicable to general nonlinear functions. 

### Cauchy Integral Formula 

The Cauchy Integral Formula can be used to calculate higher-order derivatives. 

