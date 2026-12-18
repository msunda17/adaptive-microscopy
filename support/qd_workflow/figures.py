"""Per-sample figure: survey with frames, map crops per frame, choice and reason, verdict."""
import numpy as np, matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G
def cl(a, lo=.5, hi=99.5):
    a = np.asarray(a, float); p, q = np.nanpercentile(a, lo), np.nanpercentile(a, hi); return np.clip((a-p)/(q-p+1e-9), 0, 1)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

TC={'AFM':'#0072B2','EDS':'#D55E00','FIRE':'#CC79A7'}; BOTH='#E69F00'; NONE='#7A7A7A'; VC={'right':'#1B7F4B','partly':'#F0C419','wrong':'#B3261E','unclear':'#7A7A7A','nodata':'#A9A9A9','wait':'#1F4E79'}
def unit(v,hp): ok=np.isfinite(v); f=np.where(ok,v,np.nanmedian(v)); w=G(ok.astype(float),hp)+1e-6; r=(f-G(np.where(ok,f,0),hp)/w)[ok]; return v/(1.4826*np.median(abs(r-np.median(r))))
def crop(v,cy,cx,n):                                    # square of n pixels, blank where there is no data
    o=np.full((n,n),np.nan); y0,x0=int(round(cy-n/2)),int(round(cx-n/2)); N_=len(v); ya,xa,yb,xb=max(y0,0),max(x0,0),min(y0+n,N_),min(x0+n,N_); o[ya-y0:yb-y0,xa-x0:xb-x0]=v[ya:yb,xa:xb]; return o
def mask_of(sh): M=np.zeros((1000,1000),bool); y,x,m=sh; M[y:y+m.shape[0],x:x+m.shape[1]]=m; return M
colr=lambda t:NONE if not t else BOTH if len(t)>1 else TC[t[0]]
ELN={'zinc':'zinc','carbon':'carbon','silicon':'silicon','O':'oxygen','Ca':'calcium','Mn':'manganese','Cu':'copper','Nb':'niobium','Sn':'tin','Ta':'tantalum','P':'phosphorus','Fe':'iron','Si':'silicon','S or Pb':'sulfur/lead'}
def draw(title,ov,ov_um,px_,maps_,rows,tools,area,spots=(),ovname='SE',note=''):
    n=len(rows); hgt=1.5*n+1.15; W_=16.9; fig=plt.figure(figsize=(W_,hgt)); cols=['Survey']+tools; s=1.38; x0=5.05; y0=hgt-.62
    h_ov=4.55; a=fig.add_axes([.12/W_,(y0-h_ov)/hgt,h_ov/W_,h_ov/hgt]); a.imshow(cl(ov),cmap='gray',extent=(0,ov_um,ov_um,0)); a.set_xticks([]); a.set_yticks([]); fig.text(.12/W_,(y0+.1)/hgt,f'{title} ({ov_um:.0f} µm wide, {ovname})',fontsize=14,fontweight='bold',va='bottom')
    if area: a.add_patch(plt.Rectangle((area[0],area[1]),area[2],area[3],fill=False,ec='w',ls=':',lw=1.6))
    for y,x,t in spots: a.plot(x,y,'o',ms=5,mfc=colr(t),mec='w',mew=.6)
    for r in rows:
        if r.get('box') is None: continue
        y,x,h=r['box']; c=colr(r['chosen']); a.add_patch(plt.Rectangle((x,y),h,h,fill=False,ec='k',lw=4.)); a.add_patch(plt.Rectangle((x,y),h,h,fill=False,ec=c if r['chosen'] else 'w',lw=2.3,ls='--' if r.get('dash') else '-')); bl=y<.07*ov_um; rt=x>.85*ov_um
        ins=h>.15*ov_um
        a.text(x+.02*ov_um if ins else x+h if rt else x,y+.02*ov_um if ins else y+h+.012*ov_um if bl else y-.012*ov_um,r['label'],ha='left' if ins else 'right' if rt else 'left',va='top' if ins or bl else 'bottom',color='w',fontweight='bold',bbox=dict(fc='k',ec='none',alpha=.75,pad=1.8))
    a.set_xlim(0,ov_um); a.set_ylim(ov_um,0)
    for j,t in enumerate(cols): fig.text((x0+j*(s+.07)+s/2)/W_,(y0+.1)/hgt,{'AFM':'AFM','FIRE':'FIRE'}.get(t,t),ha='center',va='bottom',fontsize=13,fontweight='bold')
    tx=x0+len(cols)*(s+.07)+.1; fig.text(tx/W_,(y0+.1)/hgt,'Choice, reason, what the maps show',va='bottom',fontsize=13,fontweight='bold'); fig.text((W_-.12-.56)/W_,(y0+.1)/hgt,'Was it right?',ha='center',va='bottom',fontsize=13,fontweight='bold'); im=None
    for i,r in enumerate(rows):
        yb=y0-(i+1)*1.5+.12; n_=int(r['w']/px_); cs=r['at']; M=mask_of(r['sh']) if r.get('sh') else None
        sv=np.nanmean([crop(r.get('survey',ov),cy/px_,cx/px_,n_) for cy,cx in cs],0); a=fig.add_axes([x0/W_,yb/hgt,s/W_,s/hgt]); ax_=[a]; a.imshow(cl(np.where(np.isfinite(sv),sv,np.nanmedian(sv)),1,99),cmap='gray',extent=(0,r['w'],r['w'],0))
        L_=next(v for v in (5,2,1,.5) if v<=r['w']*.36); a.plot([.06*r['w'],.06*r['w']+L_],[.93*r['w']]*2,color='w',lw=3.5); a.text(.06*r['w'],.89*r['w'],f'{L_:g} µm',color='w',va='bottom',fontsize=10,bbox=dict(fc='k',ec='none',alpha=.55,pad=1.))
        for j,t in enumerate(tools,1):
            a=fig.add_axes([(x0+j*(s+.07))/W_,yb/hgt,s/W_,s/hgt]); ax_.append(a); key=r.get('eds') if t=='EDS' else t; sc=r['score'].get(t); v=maps_.get(key)
            P=None if v is None else np.array([crop(v,cy/px_,cx/px_,n_) for cy,cx in cs])
            if P is None or np.isfinite(P).mean()<.03: a.set_facecolor('#F2F2F2'); a.text(.5,.5,'no data\nhere',transform=a.transAxes,ha='center',va='center',color='#555555'); a.set_xlim(0,r['w']); a.set_ylim(r['w'],0); ax_[-1]._skip=True; continue
            if M is not None: bgm=~ndi.binary_dilation(crop(M.astype(float),cs[0][0]/px_,cs[0][1]/px_,n_)>.5,iterations=6)
            else: yy,xx=np.mgrid[:n_,:n_]/n_-.5; bgm=np.hypot(yy,xx)>r.get('rin',0)
            P=np.array([q-np.nanmedian(q[bgm]) if np.isfinite(q[bgm]).any() else q*np.nan for q in P]); Q=np.nanmean(P,0); a.set_facecolor('#DDDDDD'); im=a.imshow(Q,cmap='RdBu_r',vmin=-8,vmax=8,extent=(0,r['w'],r['w'],0))
            tt=(ELN.get(key.split(' ',1)[1],key)+' ' if t=='EDS' else '')+('' if sc is None else f'{max(sc,0):.0f}' if sc>=20 else f'{max(sc,0):.1f}')
            if tt.strip(): a.text(.04,.04,tt.strip(),transform=a.transAxes,va='bottom',fontsize=10,fontweight='bold',bbox=dict(fc='w',ec='none',alpha=.85,pad=1.5))
        for t,a in zip(cols,ax_):
            a.set_xticks([]); a.set_yticks([]); ch=t in r['chosen']; [(q.set_color(TC[t] if ch else '#999999'),q.set_linewidth(.8),q.set_visible(not ch)) for q in a.spines.values()]; ch and a.add_patch(plt.Rectangle((0,0),1,1,transform=a.transAxes,fill=False,ec=TC[t],lw=4.5,zorder=20,clip_on=False))
            if M is not None and not getattr(a,'_skip',False): a.contour(np.linspace(0,r['w'],n_),np.linspace(0,r['w'],n_),np.nan_to_num(crop(ndi.binary_dilation(M,iterations=3).astype(float),cs[0][0]/px_,cs[0][1]/px_,n_)),[.5],colors='yellow' if t=='Survey' else 'k',linewidths=.9)
        bw=1.12; b=fig.add_axes([tx/W_,yb/hgt,(W_-.12-bw-.06-tx)/W_,s/hgt]); b.set_xticks([]); b.set_yticks([]); b.set_xlim(0,1); b.set_ylim(0,1); c=colr(r['chosen']); [(q.set_color(c),q.set_linewidth(1.5)) for q in b.spines.values()]; b.add_patch(plt.Rectangle((0,.81),1,.19,fc=c,ec='none')); dk='k' if c in (TC['FIRE'],BOTH) else 'w'
        b.text(.015,.905,f"{r['label']}: {r['name']}" if r['label'] else r['name'],va='center',fontweight='bold',color=dk,fontsize=12); b.text(.985,.905,' + '.join(r['chosen']) or 'BSD first',va='center',ha='right',fontweight='bold',color=dk,fontsize=12)
        b.text(.015,.765,'Why: '+r['why'],va='top',fontsize=11,linespacing=1.08); b.text(.015,.47,'Maps: '+r['result'],va='top',fontsize=11,linespacing=1.08); r.get('ask') and b.text(.015,.045,'Take first: '+r['ask'],va='bottom',fontsize=11,fontweight='bold',color='#1F4E79'); vk,vt=r['verdict']; e=fig.add_axes([(W_-.12-bw)/W_,yb/hgt,bw/W_,s/hgt]); e.set_facecolor(VC[vk]); e.set_xticks([]); e.set_yticks([]); e.set_xlim(0,1); e.set_ylim(0,1); [q.set_visible(False) for q in e.spines.values()]; fc='k' if vk=='partly' else 'w'; e.text(.5,.66,{'right':'\u2714','partly':'\u2248','wrong':'\u2718','unclear':'?','nodata':'\u2013','wait':'\u2026'}[vk],ha='center',va='center',fontsize=26,color=fc,family='DejaVu Sans'); e.text(.5,.24,vt,ha='center',va='center',fontsize=12,fontweight='bold',color=fc,linespacing=1.)
    yl=y0-h_ov-.2; L1=[plt.Line2D([],[],color=colr(t),lw=3.5,label=l) for t,l in ((['AFM'],'AFM'),(['EDS'],'EDS'),(['FIRE'],'FIRE'),(['AFM','FIRE'],'AFM and FIRE'),([],'Take BSD first')) if any(r['chosen']==t for r in rows)]
    if any(r['chosen']==[] for r in rows): L1[-1].set_color('#BBBBBB')
    if any(r.get('dash') for r in rows): L1.append(plt.Line2D([],[],color='#555555',lw=2.3,ls='--',label='Added by quick EDS'))
    if area: L1.append(plt.Line2D([],[],color='#555555',lw=1.6,ls=':',label='AFM data area'))
    if len(spots): L1.append(plt.Line2D([],[],marker='o',ls='',ms=6,mfc='#555555',mec='w',label='Small spot checked'))
    fig.legend(handles=L1,loc='upper left',bbox_to_anchor=(.1/W_,yl/hgt),ncol=2,frameon=False,title='Frame color: tool chosen',alignment='left',handlelength=1.8,columnspacing=1.2)
    yc=yl-.62-.24*((len(L1)+1)//2)-.15; cb=fig.colorbar(im,cax=fig.add_axes([.3/W_,yc/hgt,2.6/W_,.15/hgt]),orientation='horizontal',ticks=[-8,-4,0,4,8]); fig.text(.12/W_,(yc-.36)/hgt,'AFM maps show height, FIRE maps stiffness.\nBlue: lower than surroundings. Red: higher.\nUnits: fine variation of that map.\nNumber on a map: how strongly it stands\nout. Above 4 is clear.\nThick frame: the tool we chose.\n\nRight: the chosen map shows it clearly.\nPartly: only some of the chosen maps or\nspots do. Wrong: another map shows it\nbetter, or it goes the other way.'+note,va='top',fontsize=11.5,linespacing=1.15)
    return fig
