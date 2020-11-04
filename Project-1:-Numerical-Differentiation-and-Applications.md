# Project 1: Numerical Differentiation and Applications 

The purpose of this wiki page is to introduce different approaches to compute the derivative and describe their applications to some specific problems. 
In particular, we will be discussing the following: 
1. Finite Difference Method
2. Complex Step Derivative 
3. Cauchy Integral Formula 
 
## Definition of the Derivative 
The derivative of a function y = f(x) is a measure of how y changes with respect to x and is denoted as f'(x) or df/dx. 

Let's recall the definition of the derivative in terms of limits:  

The derivative of a function f at a point x is the limit: 


![definition 1](https://latex.codecogs.com/gif.latex?%5Cfrac%7Bdf%7D%7Bdx%7D%20%3D%20%5Clim_%7Bh%20%5Cto%200%7D%5Cfrac%7Bf%28x&plus;h%29-f%28x%29%7D%7Bh%7D) 

The problem here is that since we want to calculate the derivative numerically, h cannot be infinitesimal, so we need a finite approximation also known as finite difference formula. 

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
#Let's plot the derivative of a function -x**4 + 4*x**3 + 2 with domain [-10,10] letting the step size h= 0.5 using all of the finite difference methods

import numpy as np 
import matplotlib.pyplot as plt

#define the function and parameters
f = lambda x: -x**4 + 4*x**3 + 2
df = lambda x: -4*x**3 + 12*x**2 #manually took derivative of f 
h = 0.5

#draw the plots
x = np.linspace(-10,10,100) #Use 100 points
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
![](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/-10to10.png?raw=true)

So far, the results look pretty good. 
Notice that the central difference matches the curve for the theoretical derivative the best. Also, notice that as we decrease the step size h (as h-->0), the numerical solutions get closer to the analytical solution and we get more accurate results. 

But what happens if we zoom into the domain a bit? Let's say, [0,3]. 
 
We get this: 

![](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/download.png?raw=true) 

*There is one problem...*

As we can see, there is some error when using these methods. 
The question then becomes: How can we obtain more accurate results for our numerical calculations? 
We know that decreasing the step size helps, but what else? We will revisit this shortly.  

We can also use the finite differences method to approximate second derivatives and even partial derivatives. That's why the approximation of derivatives by finite differences is important for solving differential equations numerically, especially boundary value problems. 

Now, revisiting our question from earlier. 

Our results from earlier have some margin of error due to rounding and approximation as h-->0. 

We can find some error formulas for our approximations by using Taylor expansion. 

* Consider the Taylor expansion of f(x) about x: 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20%5Csmall%20f%27%28x%29%20%3D%20%5Cfrac%7Bf%28x&plus;h%29%20-%20f%28x%29%7D%7Bh%7D%20-%20%5Cfrac%7Bh%7D%7B2%7D%20f%27%27%28x%29%20-%20%5Cfrac%7Bh%5E2%7D%7B6%7D%20f%27%27%27%28x%29%20&plus;%20...)

Using this formula, the error margin will be large for the Taylor expansion on forward and backward differences as h gets smaller. There is some rounding error when subtracting terms and we need to be careful to not have a discontinuity. Thus, it is better to use Taylor expansion on the central difference, which is much more accurate.  

### Complex Step Derivative 

The Complex Step formula can be used to calculate first-order derivatives and gives an even better result. 
Complex step differentiation uses complex arithmetic to obtain the numerical value of the first derivative of a real-valued analytic function of a real variable, avoiding the precision loss in the finite differences methods. 

It can be obtained from adding a complex step ih to the Taylor series expansion of f(x) about x. 

Let F(z) be analytic, let x be a point on the real axis, and let h be a real parameter. 

* The Taylor series expansion is: 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20%5Cbegin%7Balign%7D%5Cbegin%7Baligned%7D%5Cbegin%7Bsplit%7Df%28x&plus;%20i%20h%29%20%26%3D%20f%28x%29%20&plus;%20i%20h%20f%27%28x%29%20-%20%5Cfrac%7Bh%5E2%7D%7B2%21%7D%20f%27%27%28x%29%20-%20%5Cfrac%7Bi%20h%5E3%7D%7B3%21%7D%20f%5E%7B%283%29%7D%28x%29%20&plus;%20%5Cfrac%7Bh%5E4%7D%7B4%21%7D%20f%5E%7B%284%29%7D%28x%29%20&plus;%20%5C%5C%5Cend%7Bsplit%7D%5C%5C%5Cbegin%7Bsplit%7D%26%20%5Cfrac%7Bi%20h%5E5%7D%7B5%21%7D%20f%5E%7B%285%29%7D%28x%29%20-%20%5Cfrac%7Bh%5E6%7D%7B6%21%7D%20f%5E%7B%286%29%7D%28x%29%20-...%5C%5C%5Cend%7Bsplit%7D%5Cend%7Baligned%7D%5Cend%7Balign%7D)

Which becomes 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20F%27%28x%29%20%5Capprox%20Im%28F%28x&plus;ih%29%29/h)
when h=10e-8 

The complex-step approximation approach is more accurate than the standard finite difference methods because: 
1)the Jacobian approximation does not cancel out when you subtract terms, which usually causes rounding errors, 2)it can be used on discontinuous functions, and 3) it is easily applied to general nonlinear functions. 


## Higher Order Derivative Approximations 

### Cauchy Integral Formula 

The Cauchy Integral Formula can be used to calculate higher-order derivatives. 

