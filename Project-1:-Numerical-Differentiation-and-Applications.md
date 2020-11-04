# Project 1: Numerical Differentiation and Applications 

The purpose of this wiki page is to introduce different approaches to compute the derivative and describe their applications to some specific problems. 
In particular, we will be discussing the following: 
1. Finite Difference Methods
2. Complex Step Derivative 
3. Cauchy Integral Formula 
 
## Definition of the Derivative 
The derivative of a function y = f(x) is a measure of how y changes with respect to x and is denoted as f'(x) or df/dx. 

Let's recall the definition of the derivative in terms of limits.  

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

For example, let's write a code to calculate the finite difference formulas and compare them to the what we should get analytically: 


 ```python
#Let's plot the derivative of a function -x**4 + 4*x**3 + 2 with domain [-10,10] letting the step size h= 0.5 using all of the finite difference methods

import numpy as np 
import matplotlib.pyplot as plt

#define the function and parameters
f = lambda x: -x**4 + 4*x**3 + 2
df = lambda x: -4*x**3 + 12*x**2 #analytical derivative of f 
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
plt.legend(["analytical f '(x)","Forward difference","Backward difference","Central difference"])
plt.grid()
plt.show()


```   
![](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/-10to10.png?raw=true)

So far, the results look pretty good. 
Notice that the central difference matches the curve for the analytical derivative the best. Also, notice that as we decrease the step size h (as h-->0), the numerical solutions get closer to the analytical solution and we get more accurate results. 

But what happens if we zoom into the domain a bit? Let's say, [0,3]. 
 
We get this: 

![](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/download.png?raw=true) 

*There is one problem...*

As we can see, there is some error when using these methods, the curves do not fit accurately. 
The question then becomes: How can we obtain more accurate results for our numerical calculations? 
We know that decreasing the step size helps, but what else? We will revisit this shortly.  

We can also use the finite differences method to approximate second derivatives and even partial derivatives. The approximation of derivatives by finite differences is therefore important for solving differential equations numerically, especially boundary value problems. 

Now, revisiting our question from earlier. 

Our previous results have some margin of error due to rounding and approximation as h-->0. 

We can find some error formulas for our approximations by using Taylor expansion. 

* Consider the Taylor expansion of f(x) about x: 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20%5Csmall%20f%27%28x%29%20%3D%20%5Cfrac%7Bf%28x&plus;h%29%20-%20f%28x%29%7D%7Bh%7D%20-%20%5Cfrac%7Bh%7D%7B2%7D%20f%27%27%28x%29%20-%20%5Cfrac%7Bh%5E2%7D%7B6%7D%20f%27%27%27%28x%29%20&plus;%20...)

Using this formula, the error margin will be large for the Taylor expansion on forward and backward differences as h gets smaller. There is some rounding error when subtracting the terms and we need to be careful to not have a discontinuity. Thus, it is better to use Taylor expansion on the central difference, which is much more accurate.  

### Complex Step Derivative 

The Complex Step formula can be used to calculate first-order derivatives and gives an even better result. 
Complex step differentiation uses complex arithmetic to obtain the numerical value of the first derivative of a real-valued analytic function of a real variable, avoiding the inaccuracies in the finite differences methods. 

It can be obtained from adding a complex step ih to the Taylor series expansion of f(x) about x. 

Let F(z) be analytic, let x be a point on the real axis, and let h be a real parameter. 

* The Taylor series expansion is: 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20%5Cbegin%7Balign%7D%5Cbegin%7Baligned%7D%5Cbegin%7Bsplit%7Df%28x&plus;%20i%20h%29%20%26%3D%20f%28x%29%20&plus;%20i%20h%20f%27%28x%29%20-%20%5Cfrac%7Bh%5E2%7D%7B2%21%7D%20f%27%27%28x%29%20-%20%5Cfrac%7Bi%20h%5E3%7D%7B3%21%7D%20f%5E%7B%283%29%7D%28x%29%20&plus;%20%5Cfrac%7Bh%5E4%7D%7B4%21%7D%20f%5E%7B%284%29%7D%28x%29%20&plus;%20%5C%5C%5Cend%7Bsplit%7D%5C%5C%5Cbegin%7Bsplit%7D%26%20%5Cfrac%7Bi%20h%5E5%7D%7B5%21%7D%20f%5E%7B%285%29%7D%28x%29%20-%20%5Cfrac%7Bh%5E6%7D%7B6%21%7D%20f%5E%7B%286%29%7D%28x%29%20-...%5C%5C%5Cend%7Bsplit%7D%5Cend%7Baligned%7D%5Cend%7Balign%7D)

Which becomes 

![](https://latex.codecogs.com/gif.latex?%5Cdpi%7B150%7D%20F%27%28x%29%20%5Capprox%20Im%28F%28x&plus;ih%29%29/h)
 
when h=10e-8 

The complex-step approximation approach is more accurate than the standard finite difference methods because: 
1)the Jacobian approximation does not cancel out when you subtract terms, which usually causes rounding errors, 2)it can be used on discontinuous functions, and 3) it is easily applied to general nonlinear functions. 

Let's test all four methods and see which one is the most accurate! 

```python
#The following code uses an example from: 'The Complex-Step Derivative Approximation' by Martins et al.

import numpy as np
import matplotlib.pyplot as plt

# Define the function and parameters
def f(x):
    return np.exp(x)/((np.cos(x))**3 + np.sin(x)**3)


N = 1000 #number of points

x = np.linspace(-np.pi/4,np.pi/2, N) 
y =  f(x)

# find the derivative at pi/4
point_x = np.pi/4
point_y = f(point_x)

# plot and label the figure
plt.figure()
plt.plot(x,y)
plt.plot(point_x, point_y, 'o')

plt.xlim((-np.pi/4, np.pi/2))
plt.ylim((0, 6))

plt.ylabel('f(x)')
plt.xlabel('x')
plt.annotate(xy=(-0.5,4),text=r'$f(x)=\frac{e^x}{\cos(x)^3+\sin(x)^3}$',fontsize=20)

plt.plot()
plt.show()

x = np.pi/4
fprime = df_analytic(x)
print("The analytical derivative is", fprime)

# Define the derivatives

# complex step 
def df_complex(x,h):
    return np.imag(f(x + 1j*h))/h 
fprimecp = df_complex(x,h)
print("The complex step derivative is", fprimecp)

# forward difference
def df_ff(x,h):
    return (f(x+h) - f(x))/h
# backward difference
def df_bf(x,h):
    return (f(x) - f(x-h))/h
# central difference
def df_cf(x,h):
    return (f(x+h) - f(x-h))/(2*h)
fprimec = df_cf(x,h) 
print("The central difference derivative is", fprimec)

# analytical derivative 
def df_analytic(x):
    return ((np.exp(x)*(np.cos(3*x) + np.sin(3*x)/2 + (3*np.sin(x))/2)) / 
            (np.cos(x)**3 + np.sin(x)**3)**2)


# Test derivatives as a function of derivative step size from 10e-15 to 10e-1

point_x = np.pi/4
h_values = np.logspace(-15,-1,15)

# find error for each type using error formula
error_complex = np.zeros(h_values.shape)
error_cf = np.zeros(h_values.shape)
error_bf = np.zeros(h_values.shape)
error_ff = np.zeros(h_values.shape)


for i, h in enumerate(h_values):
    error_complex[i] = np.abs(df_complex(point_x, h) - df_analytic(point_x))/np.abs(df_analytic(point_x))
    error_ff[i] = np.abs(df_ff(point_x, h) - df_analytic(point_x))/np.abs(df_analytic(point_x))
    error_bf[i] = np.abs(df_bf(point_x, h) - df_analytic(point_x))/np.abs(df_analytic(point_x))
    error_cf[i] = np.abs(df_cf(point_x, h) - df_analytic(point_x))/np.abs(df_analytic(point_x))

# Plot the results

plt.figure()
plt.loglog(h_values, error_complex, label='Complex step')
plt.loglog(h_values, error_ff, label='Forward difference')
plt.loglog(h_values, error_bf, label='Backward difference')
plt.loglog(h_values, error_cf, label='Central-difference')

plt.gca().invert_xaxis()
plt.legend()
plt.ylabel('Error')
plt.xlabel('Step size (h)')

plt.show() 

```
![graph1](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/complex1.png?raw=true)

The analytical derivative is 3.101766393836052 

The complex step derivative is 3.1442760406345602 

The central difference derivative is 3.0615118665681185

![graph2](https://github.com/angelicadiaz97/ComputationalPhysics300/blob/master/img/complex2.png?raw=true)

Here we can see that the complex step function is accurate for small step sizes, whereas the finite difference methods never matches with a high degree of accuracy. 

## Higher Order Derivative Approximations 

### Cauchy Integral Formula 

The Cauchy Integral Formula can be used to calculate higher-order derivatives. 
* Cauchy's Integral Formula for derivatives from the textbook is: 

    ![](https://latex.codecogs.com/gif.latex?%5CLARGE%20%5Cfrac%7Bd%5E%7Bn%7Df%7D%7Bdz_0%5E%7Bn%7D%7D%3D%5Cfrac%7Bm%21%7D%7B2%5Cpi%20i%7D%5Coint%20%5Cfrac%7Bf%28z%29%7D%7B%28z-z_0%29%5E%7Bn&plus;1%7D%7Ddz)

This formula allows us to calculate n-th order derivatives by turning them into integrals. 

```python

#Based on 5.22 from Newman textbook
#Let's write a program to calculate the first twenty derivatives of a complex function f(z)=exp(2*z) at z=0 using the Cauchy formula and letting N=1000.

from cmath import exp
from numpy import pi,real, array

def f(z):
    return exp(2*z)

def factorial(n):
    if n<=0:
        return 1
    else:
        return n*factorial(n-1)

N = 10000
for m in range(21):
    fmprime = 0
    for k in range(N):
        fmprime += f(exp(1j*2*pi*k/N))*exp(-1j*2*pi*k*m/N)
    print ("Derivative ",m, abs(fmprime)*factorial(m)/N)

```
Output: 

Derivative  0 1.000000000000002 

Derivative  1 1.9999999999999927 

Derivative  2 3.99999999999999 

Derivative  3 8.000000000000004 

Derivative  4 16.000000000000018 

Derivative  5 32.00000000000003 

Derivative  6 64.00000000000023 

Derivative  7 128.00000000000168 

Derivative  8 255.9999999999871 

Derivative  9 511.9999999999226 

Derivative  10 1024.0000000004459 

Derivative  11 2048.0000000048944 

Derivative  12 4095.9999997308 

Derivative  13 8191.999997679011 

Derivative  14 16383.999965787554 

Derivative  15 32767.999499965495 

Derivative  16 65535.99560571488 

Derivative  17 131071.92570951018 

Derivative  18 262142.8310233911 

Derivative  19 524271.2295622739 

Derivative  20 1048246.157988135  

* The following link shows a good numerical demonstration of Cauchy Theorem: [Cauchy Theorem Example](http://people.exeter.ac.uk/sh481/cauchy-theorem.html) 

# Conclusion 

Each method has its pros and cons for numerically approximating derivatives. It really just depends on what you are trying to do. If you need a quick first derivative calculation and don't need to be extremely accurate, you can use a simple central difference formula. The complex step is better for more accurate results, and the Cauchy formula can be applied to obtain higher order derivatives.
