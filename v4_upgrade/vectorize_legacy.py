"""Trace a learned signed-distance field and fit cubic Bezier contours.

The curve fitter is deterministic post-processing, not a learned anchor decoder.
"""
import numpy as np
from skimage.measure import find_contours


def unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else np.zeros_like(vector)


def bezier(points, t):
    t = np.asarray(t)
    one = 1-t
    return ((one**3)[:,None]*points[0] + (3*one*one*t)[:,None]*points[1]
            + (3*one*t*t)[:,None]*points[2] + (t**3)[:,None]*points[3])


def fit_segment(points, left, right, tolerance, depth=0):
    if len(points) == 2:
        distance = np.linalg.norm(points[1]-points[0])/3
        return [np.array([points[0],points[0]+left*distance,points[-1]+right*distance,points[-1]])]
    lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
    cumulative = np.r_[0,np.cumsum(lengths)]
    if cumulative[-1] < 1e-9:
        return []
    t = cumulative/cumulative[-1]
    b0,b1,b2,b3 = (1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3
    a1,a2 = b1[:,None]*left,b2[:,None]*right
    matrix = np.array([[np.sum(a1*a1),np.sum(a1*a2)],[np.sum(a1*a2),np.sum(a2*a2)]])
    residual = points-(b0+b1)[:,None]*points[0]-(b2+b3)[:,None]*points[-1]
    rhs = np.array([np.sum(a1*residual),np.sum(a2*residual)])
    determinant = np.linalg.det(matrix)
    alpha = np.linalg.solve(matrix,rhs) if abs(determinant)>1e-12 else np.array([-1.,-1.])
    distance = np.linalg.norm(points[-1]-points[0])
    if min(alpha)<1e-6*distance or max(alpha)>4*cumulative[-1]:
        alpha = np.array([distance/3,distance/3])
    curve = np.array([points[0],points[0]+alpha[0]*left,points[-1]+alpha[1]*right,points[-1]])
    errors = ((bezier(curve,t)-points)**2).sum(axis=1)
    split = int(errors.argmax())
    if errors[split] <= tolerance*tolerance:
        return [curve]
    if split == 0 or split == len(points)-1:
        split = len(points)//2
    if depth >= 24:
        return [np.array([p,p+(q-p)/3,p+2*(q-p)/3,q]) for p,q in zip(points[:-1],points[1:])]
    center = unit(points[split-1]-points[split+1])
    return (fit_segment(points[:split+1],left,center,tolerance,depth+1)
            +fit_segment(points[split:],-center,right,tolerance,depth+1))


def contour_curves(points,tolerance):
    # The marching-squares contours are closed, retaining the repeated final point.
    if np.linalg.norm(points[0]-points[-1])>1e-6:
        points=np.vstack((points,points[0]))
    mid=len(points)//2
    tangent=unit(points[1]-points[-2])
    middle=unit(points[mid+1]-points[mid-1])
    return (fit_segment(points[:mid+1],tangent,-middle,tolerance)
            +fit_segment(points[mid:],middle,-tangent,tolerance))


def field_to_svg(field, size=256, tolerance=.35):
    field=np.asarray(field,dtype=np.float64).squeeze()
    if field.ndim!=2 or not np.isfinite(field).all():
        raise ValueError('Expected a finite 2D signed-distance field')
    height,width=field.shape
    contours=find_contours(np.pad(field,1,constant_values=-1),level=0,fully_connected='high')
    commands=[]
    segments=0
    component_count=0
    for contour in contours:
        if len(contour)<4:
            continue
        points=np.column_stack(((contour[:,1]-.5)*size/width,(contour[:,0]-.5)*size/height))
        if abs(np.sum(points[:-1,0]*points[1:,1]-points[1:,0]*points[:-1,1]))*.5 < .15:
            continue
        curves=contour_curves(points,tolerance)
        if not curves:
            continue
        component_count+=1
        commands.append(f'M {curves[0][0,0]:.5f} {curves[0][0,1]:.5f}')
        for curve in curves:
            if not np.isfinite(curve).all():
                raise ValueError('Non-finite Bezier control point')
            commands.append('C '+' '.join(f'{v:.5f}' for v in curve[1:].reshape(-1)))
            segments+=1
        commands.append('Z')
    svg=('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">\n'
         '<rect width="256" height="256" fill="white"/>\n'
         '<path fill="black" fill-rule="evenodd" d="'+' '.join(commands)+'"/>\n</svg>\n')
    return svg,{'closed_contours':component_count,'cubic_segments':segments,'fit_tolerance_svg_pixels':tolerance}
