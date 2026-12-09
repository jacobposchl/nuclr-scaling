"""Small shared presentation helpers for decoding figures."""


def zoom_decoding_axis(ax, curves, rate):
    """Frame encoder scores, retaining an explicit legend value for off-axis rates."""
    import math
    values=[value for curve in curves for value in curve['y']]
    span=max(values)-min(values)
    step=5 if span>=12 else 2
    lower=max(0,step*math.floor((min(values)-max(2,.15*span))/step))
    upper=min(100,step*math.ceil((max(values)+max(3,.25*span))/step))
    ax.set_ylim(lower,upper)
    ax.set_yticks(list(range(lower,upper+1,step)))
    label='Rate' if lower<=rate<=upper else f'Rate {rate:.1f}% (below axis)'
    ax.axhline(rate,color='#777777',ls=(0,(4,3)),lw=1.5,label=label,zorder=2)


def label_peaks(ax, curves):
    """Label observed maxima; earliest epoch breaks exact ties. Avoid label overlap."""
    from matplotlib.transforms import Bbox
    ax.figure.canvas.draw()
    renderer=ax.figure.canvas.get_renderer()
    occupied=[]
    peaks=[]
    for curve in curves:
        best=max(range(len(curve['y'])),key=lambda i:(curve['y'][i],-curve['x'][i]))
        peaks.append((curve['x'][best],curve['y'][best],curve['color']))
    point_boxes=[]
    for curve in curves:
        for x,y in zip(curve['x'],curve['y']):
            px,py=ax.transData.transform((x,y)); point_boxes.append(Bbox.from_bounds(px-4,py-4,8,8))
    for x,y,color in sorted(peaks,key=lambda p:-p[1]):
        horizontal=('left' if x<=6 else 'right' if x>=29 else 'center')
        xoffset=3 if x<=6 else -3 if x>=29 else 0
        candidates=[(xoffset,10),(xoffset,-15),(xoffset,22),(xoffset,-27),
                    (20,10),(-20,10),(25,-15),(-25,-15),(35,22),(-35,22),(0,34),(0,-39)]
        annotation=None
        for dx,dy in candidates:
            if annotation is not None: annotation.remove()
            annotation=ax.annotate(f'{y:.1f}%',xy=(x,y),xytext=(dx,dy),textcoords='offset points',
                ha=horizontal,va='center',fontsize=8.5,fontweight='normal',color=color,zorder=7,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.0),
                arrowprops=dict(arrowstyle='-',color=color,lw=.55,alpha=.65,shrinkA=3,shrinkB=4))
            # Text extents only: the leader line is allowed to meet its own peak.
            annotation.update_positions(renderer)
            annotation.update_bbox_position_size(renderer)
            bounds=annotation.get_bbox_patch().get_window_extent(renderer).expanded(1.08,1.15)
            inside=ax.bbox.contains(bounds.x0,bounds.y0) and ax.bbox.contains(bounds.x1,bounds.y1)
            if inside and not any(bounds.overlaps(other) for other in occupied+point_boxes): break
        occupied.append(bounds)
        ax.scatter([x],[y],s=50,facecolors='none',edgecolors=color,linewidths=.85,zorder=6)
