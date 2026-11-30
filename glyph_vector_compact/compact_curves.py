"""Corner-aware, reparameterized cubic fitting with explicit straight segments."""
import numpy as np
from scipy.signal import savgol_filter,find_peaks
from skimage.measure import find_contours
from smooth_join_fit import smooth_refit


def unit(v):
    n=np.linalg.norm(v)
    return v/n if n>1e-12 else np.zeros_like(v)


def evaluate(q,t):
    t=np.asarray(t)[:,None];s=1-t
    return s**3*q[0]+3*s*s*t*q[1]+3*s*t*t*q[2]+t**3*q[3]


def generate(points,u,left,right):
    t=u[:,None];s=1-t
    # Solve both control-point coordinates; endpoint tangents are regularized
    # after fitting so pixel-level tangent noise cannot force extra anchors.
    basis=np.column_stack(((3*s*s*t).ravel(),(3*s*t*t).ravel()))
    residual_free=points-s**3*points[0]-t**3*points[-1]
    gram=basis.T@basis
    if abs(np.linalg.det(gram))>1e-12 and len(points)>3:
        controls=np.linalg.solve(gram,basis.T@residual_free)
        polygon=np.vstack((points[0],controls,points[-1]))
        if np.linalg.norm(np.diff(polygon,axis=0),axis=1).sum()<3*np.linalg.norm(np.diff(points,axis=0),axis=1).sum():
            return polygon
    a1=3*s*s*t*left;a2=3*s*t*t*right
    residual=points-(s**3+3*s*s*t)*points[0]-(3*s*t*t+t**3)*points[-1]
    c=np.array([[np.sum(a1*a1),np.sum(a1*a2)],[np.sum(a1*a2),np.sum(a2*a2)]])
    rhs=np.array([np.sum(a1*residual),np.sum(a2*residual)])
    length=np.linalg.norm(points[-1]-points[0])
    alpha=np.linalg.solve(c,rhs) if abs(np.linalg.det(c))>1e-12 else np.array([-1.,-1.])
    if min(alpha)<length*1e-6 or max(alpha)>np.linalg.norm(np.diff(points,axis=0),axis=1).sum()*3:
        alpha=np.array([length/3,length/3])
    return np.array([points[0],points[0]+left*alpha[0],points[-1]+right*alpha[1],points[-1]])


def parameters(q,points,u):
    t=u[:,None];s=1-t
    value=evaluate(q,u)
    d=3*(q[1:]-q[:-1]);dd=2*(d[1:]-d[:-1])
    first=s*s*d[0]+2*s*t*d[1]+t*t*d[2]
    second=s*dd[0]+t*dd[1]
    difference=value-points
    denominator=np.sum(first*first+difference*second,axis=1)
    numerator=np.sum(difference*first,axis=1)
    step=np.divide(numerator,denominator,out=np.zeros_like(u),where=np.abs(denominator)>1e-12)
    step=np.clip(step,-.1,.1)
    updated=np.clip(u-step,0,1);updated[0]=0;updated[-1]=1
    if np.any(np.diff(updated)<0):
        updated=(u+updated)/2
        if np.any(np.diff(updated)<0):updated=np.maximum.accumulate(updated)
    return updated


def fit(points,left,right,tolerance,depth=0):
    if len(points)<2:return []
    chord=points[-1]-points[0];length=np.linalg.norm(chord)
    if length>1e-10:
        t=np.clip((points-points[0])@chord/(length*length),0,1)
        line_error=np.linalg.norm(points-(points[0]+t[:,None]*chord),axis=1).max()
        quarter=max(1,len(points)//4)
        begin=unit(points[quarter]-points[0]);end=unit(points[-1]-points[-1-quarter])
        turn=np.degrees(np.arccos(np.clip(begin@end,-1,1)))
        if line_error<=tolerance and length>=8 and turn<=3:return [('L',np.array([points[0],points[-1]]))]
    distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    if distances[-1]<1e-10:return []
    u=distances/distances[-1]
    best=None;best_error=float('inf');best_split=len(points)//2
    for iteration in range(9):
        q=generate(points,u,left,right)
        errors=np.sum((evaluate(q,u)-points)**2,axis=1)
        split=int(errors.argmax());error=float(errors[split])
        if error<best_error:best,best_error,best_split=q,error,split
        if error<=tolerance*tolerance:return [('C',q)]
        new_u=parameters(q,points,u)
        if np.max(np.abs(new_u-u))<1e-5:break
        u=new_u
    split=best_split
    if split<=0 or split>=len(points)-1:split=len(points)//2
    if len(points)<=3:
        distance=np.linalg.norm(points[-1]-points[0])/3
        return [('C',np.array([points[0],points[0]+left*distance,points[-1]+right*distance,points[-1]]))]
    if depth>=24:return [('L',np.array([p,q])) for p,q in zip(points[:-1],points[1:])]
    k=min(4,split,len(points)-split-1)
    tangent=unit(points[split-k]-points[split+k])
    if np.linalg.norm(tangent)<1e-10:tangent=unit(points[split]-points[split+1])
    return fit(points[:split+1],left,tangent,tolerance,depth+1)+fit(points[split:],-tangent,right,tolerance,depth+1)


def align_join(first,second):
    op_a,a=first;op_b,b=second
    outgoing=unit(a[-1]-a[-2]);incoming=unit(b[1]-b[0])
    if outgoing@incoming<.85:return
    if op_a=='L' and op_b=='C':b[1]=b[0]+outgoing*max(0,(b[1]-b[0])@outgoing)
    elif op_a=='C' and op_b=='L':a[-2]=a[-1]-incoming*max(0,(a[-1]-a[-2])@incoming)
    elif op_a==op_b=='C':
        direction=unit(outgoing+incoming)
        a[-2]=a[-1]-direction*np.linalg.norm(a[-1]-a[-2])
        b[1]=b[0]+direction*np.linalg.norm(b[1]-b[0])


def contour_segments(points,tolerance=.4,smoothing=.8,corner_angle=55):
    if np.linalg.norm(points[0]-points[-1])>1e-9:points=np.vstack((points,points[0]))
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    total=length[-1]
    count=max(12,int(np.ceil(total/.5)))
    arclength=np.linspace(0,total,count,endpoint=False)
    ring=np.column_stack([np.interp(arclength,length,points[:,j]) for j in (0,1)])
    delta=total/count
    k=max(2,int(round(2/delta)))
    incoming=ring-np.roll(ring,k,axis=0);outgoing=np.roll(ring,-k,axis=0)-ring
    cosine=np.sum(incoming*outgoing,axis=1)/np.maximum(1e-12,np.linalg.norm(incoming,axis=1)*np.linalg.norm(outgoing,axis=1))
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    tiled=np.r_[angle,angle,angle]
    peaks,_=find_peaks(tiled,height=corner_angle,distance=max(2,int(round(3/delta))))
    corners=np.unique(peaks[(peaks>=count)&(peaks<2*count)]-count)
    if smoothing>0 and count>=9:
        window=min(count-(1-count%2),max(5,2*int(round(smoothing/delta))+1))
        smoothed=savgol_filter(ring,window,2,axis=0,mode='wrap')
        protection=np.ones(count)
        for corner in corners:
            indices=np.arange(count)
            distance=np.minimum((indices-corner)%count,(corner-indices)%count)*delta
            protection=np.minimum(protection,np.clip((distance-1.0)/1.5,0,1))
        ring=ring+(smoothed-ring)*protection[:,None]
    has_sharp_corners=len(corners)>0
    if len(corners)==0:
        corners=np.unique([ring[:,0].argmin(),ring[:,0].argmax(),ring[:,1].argmin(),ring[:,1].argmax()])
    if len(corners)<2:corners=np.unique(np.r_[corners,(corners[0]+count//2)%count])
    corners=np.sort(corners)
    result=[]
    extended=np.vstack((ring,ring))
    for i,start in enumerate(corners):
        stop=corners[(i+1)%len(corners)]
        if stop<=start:stop+=count
        piece=extended[start:stop+1]
        step=min(4,max(1,(len(piece)-1)//3))
        left=unit(piece[step]-piece[0]);right=unit(piece[-1-step]-piece[-1])
        pieces=fit(piece,left,right,tolerance)
        if has_sharp_corners:pieces=smooth_refit(pieces,piece)
        result.extend(pieces)
    if not has_sharp_corners:
        start=corners[0]
        ordered=np.vstack((ring[start:],ring[:start],ring[start:start+1]))
        result=smooth_refit(result,ordered,closed=True)
    return result


def field_to_svg(field,size=256,tolerance=.4,smoothing=.8,corner_angle=55):
    field=np.asarray(field,dtype=float).squeeze()
    if field.ndim!=2 or not np.isfinite(field).all():raise ValueError('Invalid distance field')
    contours=find_contours(np.pad(field,1,constant_values=-1),0,fully_connected='high')
    commands=[];cubic=0;lines=0;anchors=0;closed=0
    for contour in contours:
        if len(contour)<4:continue
        points=np.column_stack(((contour[:,1]-.5)*size/field.shape[1],(contour[:,0]-.5)*size/field.shape[0]))
        area=abs(np.sum(points[:-1,0]*points[1:,1]-points[1:,0]*points[:-1,1]))/2
        if area<.15:continue
        segments=contour_segments(points,tolerance,smoothing,corner_angle)
        if not segments:continue
        start=segments[0][1][0];commands.append(f'M {start[0]:.6f} {start[1]:.6f}')
        for op,curve in segments:
            if not np.isfinite(curve).all():raise ValueError('Non-finite control point')
            if op=='L':commands.append(f'L {curve[-1,0]:.6f} {curve[-1,1]:.6f}');lines+=1
            else:commands.append('C '+' '.join(f'{v:.6f}' for v in curve[1:].reshape(-1)));cubic+=1
            anchors+=1
        commands.append('Z');closed+=1
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">\n'
         f'<rect width="{size}" height="{size}" fill="white"/>\n'
         '<path fill="black" fill-rule="evenodd" d="'+' '.join(commands)+'"/>\n</svg>\n')
    return svg,{'closed_contours':closed,'anchor_points':anchors,'cubic_segments':cubic,'line_segments':lines,
                'fit_tolerance_svg_pixels':tolerance,'smoothing_arc_pixels':smoothing,'corner_angle_degrees':corner_angle,
                'optimizer':'corner-aware line/cubic fitting with Newton reparameterization'}
