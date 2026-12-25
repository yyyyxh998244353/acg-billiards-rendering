#ifndef ACG_SOFT_INTERVALS_H_INCLUDED
#define ACG_SOFT_INTERVALS_H_INCLUDED

// Include inside acg_scene_detail after the room, Hit and lamp declarations.
// The lamp faces -Y; its long axis is X, centred at X=0. All coordinates
// (including slice z and the returned interval endpoints) are world metres.
struct SoftEmitter { float y,z,hx,hz; };
constexpr SoftEmitter soft_lamp={light_y,light_z,light_hx,light_hz};
struct SoftInterval { double a,b; };
struct SoftSlice {
    SoftInterval visible[17]; // sorted, disjoint, positive length; only [0,count) is valid
    int count;
    double geometry;          // integral of cos(receiver)*cos(lamp)/distance^2 dx
};

// Intersect [a,b] with k*x <= c. Only positive-length spans affect radiance.
ACG_HD inline bool soft_clip(double k,double c,double &a,double &b) {
    if(k>0) b=fmin(b,c/k);
    else if(k<0) a=fmax(a,c/k);
    else if(c<0) return false;
    return a<b;
}

// Slice plane coordinates: X is along the emitter, D is along the unit vector
// from the origin towards the line in YZ. The line is at D=length>0. The
// sphere cuts this plane in a disk (u,v), of squared radius r2. Project the
// disk onto the *finite* segments to the emitter, not the double tangent cone.
ACG_HD inline bool soft_disk_interval(double u,double v,double r2,double outside,
                                      double length,double &a,double &b) {
    if(r2<=0) return false; // empty section or point tangency of zero measure
    double r=sqrt(r2);
    if(v+r<=0 || v-r>=length) return false;
    if(outside<0) return true; // origin strictly inside: all segments enter the ball

    // Tangent directions (X,D), ordered by angle measured from forward D.
    // They need not both point forward. Clip with oriented half-planes instead
    // of dividing their X by D (which fails for unbounded shadows). At surface
    // contact t=0 these reduce to the inward half-plane dot(C,ray)>=0.
    double t=sqrt(outside);
    double xl=u*t-v*r, dl=v*t+u*r;
    double xr=u*t+v*r, dr=v*t-u*r;
    if(v+r>length) {
        // A tangent contact beyond the segment end is replaced by the rim
        // at D=length. Contact depth is direction.D * t / |(u,v)|^2.
        double limit=length*(u*u+v*v), dv=length-v;
        double half=sqrt(fmax(0.,(r-dv)*(r+dv)));
        if(dl*t>limit) { xl=u-half; dl=length; }
        if(dr*t>limit) { xr=u+half; dr=length; }
    }
    return soft_clip(-dl,-xl*length,a,b) && soft_clip(dr,xr*length,a,b);
}

#if !defined(__CUDA_ARCH__) && !defined(ACG_NO_INLINE_TRIG)
// Inline double-precision atan2(y, x) for finite y > 0 using exact-rational 3-segment
// reduction (0, 0.5, 1.0 -> |u| <= 33/128) + degree-25 Estrin polynomial (<= 2 ULP, <= 2.3e-16 rel).
inline double soft_atan2_pos(double y, double x) noexcept {
    const double ax = fabs(x);
    if (!(y > 0.0 && y < 1.e150 && ax < 1.e150)) {
        return atan2(y, x);
    }
    const bool swap = (y > ax);
    const double a = swap ? ax : y;
    const double b = swap ? y : ax;
    constexpr double kAtanHalfHi = 0.46364760900080609352;
    constexpr double kAtanHalfLo = 2.2698777452961687e-17;
    constexpr double kPi4Hi      = 0.78539816339744827900;
    constexpr double kPi4Lo      = 3.0616169978683830e-17;
    constexpr double kPi2Hi      = 1.57079632679489655800;
    constexpr double kPi2Lo      = 6.1232339957367660e-17;
    constexpr double kPiHi       = 3.14159265358979311600;
    constexpr double kPiLo       = 1.2246467991473532e-16;
    double u, off_hi, off_lo;
    if (a <= 0.2578125 * b) {
        u = a / b;
        off_hi = 0.0;
        off_lo = 0.0;
    } else if (a <= 0.6875 * b) {
        u = (2.0 * a - b) / (2.0 * b + a);
        off_hi = kAtanHalfHi;
        off_lo = kAtanHalfLo;
    } else {
        u = (a - b) / (a + b);
        off_hi = kPi4Hi;
        off_lo = kPi4Lo;
    }
    const double u2 = u * u;
    const double u4 = u2 * u2;
    const double u8 = u4 * u4;
    const double p01 = fma(u2,  1.0 / 5.0,  -1.0 / 3.0);
    const double p23 = fma(u2,  1.0 / 9.0,  -1.0 / 7.0);
    const double p45 = fma(u2,  1.0 / 13.0, -1.0 / 11.0);
    const double p67 = fma(u2,  1.0 / 17.0, -1.0 / 15.0);
    const double p89 = fma(u2,  1.0 / 21.0, -1.0 / 19.0);
    const double pAB = fma(u2,  1.0 / 25.0, -1.0 / 23.0);
    const double q0 = fma(u4, p23, p01);
    const double q1 = fma(u4, p67, p45);
    const double q2 = fma(u4, pAB, p89);
    const double poly = fma(u8, fma(u8, q2, q1), q0);
    const double at = fma(u * u2, poly, u);
    const double lo_sum = at + off_lo;
    if (x >= 0.0) {
        return !swap ? (off_hi + lo_sum) : ((kPi2Hi - off_hi) + (kPi2Lo - lo_sum));
    }
    return !swap ? ((kPiHi - off_hi) + (kPiLo - lo_sum)) : ((kPi2Hi + off_hi) + (kPi2Lo + lo_sum));
}
#endif

// a,b relative to receiver X; h2=height^2, s2=h2+(z-p.z)^2, s=sqrt(s2).
// Integral of h2/(x^2+s2)^2. Use a single atan2 of the angle difference
// rather than subtracting nearly equal antiderivatives for narrow slivers.
ACG_HD inline double soft_cosine_integral(double a,double b,double h2,double s2,double s) {
    double w=b-a, ab=a*b;
#if !defined(ACG_SOFT_FP64_STRICT) && (defined(__CUDA_ARCH__) || defined(ACG_SOFT_FP32_WIDE))
    if(fabs(w)>0.05 && (s2+ab)>0.05*s2 && ab<=s2) {
        const float h2f=static_cast<float>(h2), s2f=static_cast<float>(s2);
        if(s2f>1.e-30f) {
            const float af=static_cast<float>(a), bf=static_cast<float>(b);
            const float sf=static_cast<float>(s), wf=bf-af, abf=af*bf;
            return static_cast<double>((.5f*h2f/s2f)*(wf*(s2f-abf)/((af*af+s2f)*(bf*bf+s2f)) + atan2f(sf*wf,s2f+abf)/sf));
        }
    }
#endif
#if !defined(__CUDA_ARCH__) && !defined(ACG_NO_INLINE_TRIG)
    return (.5*h2/s2)*(w*(s2-ab)/((a*a+s2)*(b*b+s2)) + soft_atan2_pos(s*w,s2+ab)/s);
#else
    return (.5*h2/s2)*(w*(s2-ab)/((a*a+s2)*(b*b+s2)) + atan2(s*w,s2+ab)/s);
#endif
}

// Build one slice at a supplied world z (draw it in [lamp.z-hz,lamp.z+hz]).
// Finite scene inputs, lamp above the receiver, and 16 spherical blockers.
// Use shadow_dy=0 for mathematical visibility from p. Use eps after a successful
// soft_eligible check to match direct_sample's displaced visibility origin;
// the two cosines and inverse square ALWAYS use the undisplaced shading point.
// false means unsupported configuration (fall back), NOT a black sample.
template<bool StageTwoBallRadii=false>
ACG_HD inline bool soft_slice(Vec p,const Vec centers[16],double z,SoftSlice &out,
                              SoftEmitter lamp=soft_lamp,double rad=radius,float shadow_dy=0,
                              uint32_t blocker_mask=0xffffu) {
    out.count=0; out.geometry=0;
    const float org_y=p.y+shadow_dy; // same float addition as p+n*eps
    const double h=double(lamp.y)-p.y, dy=double(lamp.y)-org_y, dz=z-p.z;
    if(!(h>0 && dy>0 && lamp.hx>0 && lamp.hz>0 && rad>=0)) return false;
    const double length=sqrt(dy*dy+dz*dz), ey=dy/length, ez=dz/length;
    const double xmin=-double(lamp.hx)-p.x, xmax=double(lamp.hx)-p.x;
    // Use the output array as sorted blocker scratch, in receiver-relative X.
    int nblocked=0;
    for(uint32_t mask=blocker_mask&0xffffu;mask;mask&=mask-1) {
#if defined(__CUDA_ARCH__)
        const int i=__ffs(static_cast<int>(mask))-1;
#elif defined(_MSC_VER)
        unsigned long idx;
        _BitScanForward(&idx,mask);
        const int i=int(idx);
#else
        const int i=__builtin_ctz(mask);
#endif
        const double ball_radius=StageTwoBallRadii?double(ball_surface_radius(i,2)):rad;
        const double cy=double(centers[i].y)-org_y, cz=double(centers[i].z)-p.z;
        const double perp=cy*ez-cz*ey, r2=(ball_radius-perp)*(ball_radius+perp);
        if(r2<=0) continue;
        const double u=double(centers[i].x)-p.x, v=cy*ey+cz*ez;
        const double outside=u*u+cz*cz+(cy-ball_radius)*(cy+ball_radius);
        double a=xmin,b=xmax;
        if(!soft_disk_interval(u,v,r2,outside,length,a,b)) continue;
        if(a==xmin && b==xmax) return true;
        int j=nblocked++;
        while(j>0 && out.visible[j-1].a>a) { out.visible[j]=out.visible[j-1]; --j; }
        out.visible[j]={a,b};
    }
    // Complement the union in one sweep. We write at most one gap per input
    // blocker, so never overwrite an unread interval (including nested ones).
    double cursor=xmin, h2=h*h, s2=h2+dz*dz, s=shadow_dy==0?length:sqrt(s2);
    for(int i=0;i<=nblocked;++i) {
        const SoftInterval block=i<nblocked?out.visible[i]:SoftInterval{xmax,xmax};
        if(block.a>cursor) {
            out.visible[out.count++]={cursor+p.x,block.a+p.x};
            out.geometry+=soft_cosine_integral(cursor,block.a,h2,s2,s);
        }
        cursor=fmax(cursor,block.b);
    }
    return true;
}

ACG_HD inline bool soft_visible(const SoftSlice &s,double x) {
    for(int i=0;i<s.count;++i) {
        if(x<s.visible[i].a) return false;
        if(x<s.visible[i].b) return true;
    }
    return false;
}

// Register-only 0/1-blocker fast path matching soft_slice + soft_visible bit-for-bit
// without allocating a 288-byte SoftSlice array in thread-local stack memory.
template<bool StageTwoBallRadii=false>
ACG_HD inline bool soft_slice_eval_01(Vec p,const Vec centers[16],double z,double qx,
                                      double& out_geometry,bool& out_visible,
                                      SoftEmitter lamp,double rad,float shadow_dy,
                                      uint32_t blocker_mask) {
    out_geometry=0.0; out_visible=false;
    const float org_y=p.y+shadow_dy;
    const double h=double(lamp.y)-p.y, dy=double(lamp.y)-org_y, dz=z-p.z;
    if(!(h>0 && dy>0 && lamp.hx>0 && lamp.hz>0 && rad>=0)) return false;
    const double length=sqrt(dy*dy+dz*dz), ey=dy/length, ez=dz/length;
    const double xmin=-double(lamp.hx)-p.x, xmax=double(lamp.hx)-p.x;
    const uint32_t mask=blocker_mask&0xffffu;
    if((mask&(mask-1u))!=0u) return false;
    bool has_block=false;
    double ba=xmin, bb=xmax;
    if(mask) {
#if defined(__CUDA_ARCH__)
        const int i=__ffs(static_cast<int>(mask))-1;
#elif defined(_MSC_VER)
        unsigned long idx;
        _BitScanForward(&idx,mask);
        const int i=int(idx);
#else
        const int i=__builtin_ctz(mask);
#endif
        const double ball_radius=StageTwoBallRadii?double(ball_surface_radius(i,2)):rad;
        const double cy=double(centers[i].y)-org_y, cz=double(centers[i].z)-p.z;
        const double perp=cy*ez-cz*ey, r2=(ball_radius-perp)*(ball_radius+perp);
        if(r2>0) {
            const double u=double(centers[i].x)-p.x, v=cy*ey+cz*ez;
            const double outside=u*u+cz*cz+(cy-ball_radius)*(cy+ball_radius);
            if(soft_disk_interval(u,v,r2,outside,length,ba,bb)) {
                if(ba==xmin && bb==xmax) return true;
                has_block=true;
            }
        }
    }
    const double h2=h*h, s2=h2+dz*dz, s=shadow_dy==0?length:sqrt(s2);
    if(!has_block) {
        if(xmax>xmin) {
            out_geometry=soft_cosine_integral(xmin,xmax,h2,s2,s);
            out_visible=(qx>=xmin+p.x && qx<xmax+p.x);
        }
        return true;
    }
    double cursor=xmin;
    if(ba>cursor) {
        out_geometry+=soft_cosine_integral(cursor,ba,h2,s2,s);
        if(qx>=cursor+p.x && qx<ba+p.x) out_visible=true;
    }
    cursor=fmax(cursor,bb);
    if(xmax>cursor) {
        out_geometry+=soft_cosine_integral(cursor,xmax,h2,s2,s);
        if(qx>=cursor+p.x && qx<xmax+p.x) out_visible=true;
    }
    return true;
}

template<bool StageTwoBallRadii=false>
ACG_HD ACG_NOINLINE inline bool soft_slice_eval_multi_cold(
    Vec p,const Vec centers[16],double z,double qx,double& out_geometry,bool& out_visible,
    SoftEmitter lamp,double rad,float shadow_dy,uint32_t blocker_mask) {
    SoftSlice slice;
    if(!soft_slice<StageTwoBallRadii>(p,centers,z,slice,lamp,rad,shadow_dy,blocker_mask)) return false;
    out_geometry=slice.geometry;
    out_visible=soft_visible(slice,qx);
    return true;
}

// Receiver-to-rectangle pyramid. Cross-sections are horizontal rectangles;
// each edge coordinate is affine in y. Bound the portion in a box's Y slab
// with the extrema at the two clipped heights. This may reject clear beams,
// but cannot accept one passing through a primitive's bounds. In particular,
// checking just the centre ray or just the receiver's XZ is not sufficient.
struct SoftBeam { Vec org; double height,xlo,xhi,zlo,zhi; };
ACG_HD inline bool soft_beam_overlaps(const SoftBeam &b,Box box) {
    const double pad=.25*eps;
    double y0=fmax(0.,double(box.a.y)-pad-b.org.y);
    double y1=fmin(b.height,double(box.b.y)+pad-b.org.y);
    if(y0>y1) return false;
    return b.org.x+fmin(y0*b.xlo,y1*b.xlo)<=box.b.x+pad &&
           b.org.x+fmax(y0*b.xhi,y1*b.xhi)>=box.a.x-pad &&
           b.org.z+fmin(y0*b.zlo,y1*b.zlo)<=box.b.z+pad &&
           b.org.z+fmax(y0*b.zhi,y1*b.zhi)>=box.a.z-pad;
}

// Check contact clearance against a subset of spheres (default all 16).
ACG_HD inline bool soft_contact_clear(Vec org,const Vec centers[16],uint32_t mask=0xffffu,
                                      SoftEmitter lamp=soft_lamp,double rad=radius) {
    const double h=double(lamp.y)-org.y;
    if(!(h>4*eps)) return false;
    const double safe=rad+4*eps;
    for(uint32_t m=mask&0xffffu;m;m&=m-1) {
#if defined(__CUDA_ARCH__)
        const int i=__ffs(static_cast<int>(m))-1;
#elif defined(_MSC_VER)
        unsigned long idx;
        _BitScanForward(&idx,m);
        const int i=int(idx);
#else
        const int i=__builtin_ctz(m);
#endif
        const double x=double(centers[i].x)-org.x, y=double(centers[i].y)-org.y;
        const double z=double(centers[i].z)-org.z;
        if(x*x+y*y+z*z<=safe*safe || y+safe>=h) return false;
    }
    return true;
}

// Certify the whole rectangle once per shading point, before drawing samples.
// Only the front of the flat felt slate qualifies. Query the actual static BVH
// (including cushions, pocket wells, the alpha card and optional glass); no
// assumption that the off-axis lamp is contained by the table footprint.
ACG_HD inline bool soft_eligible_common(int stage,const Hit &hit,Vec p,Vec geometric,const Vec centers[16],
                                        SoftEmitter lamp=soft_lamp,double rad=radius) {
    if(stage!=2 || hit.mat!=Felt || hit.normal.y!=1 || geometric.x!=0 || geometric.y!=1 || geometric.z!=0 ||
       fabsf(p.y)>.25f*eps || !(lamp.hx>0 && lamp.hz>0 && rad>=0)) return false;
    Vec org=p+geometric*eps;
    const double h=double(lamp.y)-org.y;
    if(!soft_contact_clear(org,centers,0xffffu,lamp,rad)) return false;
    SoftBeam beam={org,h,(-double(lamp.hx)-org.x)/h,(double(lamp.hx)-org.x)/h,
                   (double(lamp.z)-lamp.hz-org.z)/h,(double(lamp.z)+lamp.hz-org.z)/h};
    const StaticScene &r=room();
    for(int i=0;i<r.nodes;) {
        const Node &node=r.n[i];
        if(!soft_beam_overlaps(beam,node.box)) { i=node.escape; continue; }
        for(int j=node.first;j<node.first+node.count;++j)
            if(soft_beam_overlaps(beam,r.p[j].box)) return false;
        ++i;
    }
    return true;
}

ACG_HD inline bool soft_eligible(int stage,const Hit &hit,Vec p,Vec n,const Vec centers[16],
                                 SoftEmitter lamp=soft_lamp,double rad=radius) {
    if(n.x!=0 || n.y!=1 || n.z!=0) return false;
    return soft_eligible_common(stage,hit,p,n,centers,lamp,rad);
}

// Relief-aware eligibility: geometric plane must be flat felt (0,1,0) at y=0,
// and shading normal n must stay near vertical (n.y >= 0.7) so the horizontal
// control variate reduces variance without introducing bias.
ACG_HD inline bool soft_eligible_relief(int stage,const Hit &hit,Vec p,Vec geometric,Vec n,
                                        const Vec centers[16],SoftEmitter lamp=soft_lamp,double rad=radius) {
    if(!(n.y>=0.7f)) return false;
    return soft_eligible_common(stage,hit,p,geometric,centers,lamp,rad);
}

// Unbiased integration with scene.h's *existing* MIS partition:
// At an eligible vertex replace ONLY rectangular NEE. For each of N slices
// draw uniform z (stratification OK) and independent uniform x on the lamp.
// Let C be an x-independent RGB control, e.g. m.diffuse/pi, G=h^2/dist^4,
// and V=soft_visible(slice,x). The slice's radiance contribution is
//
//   Le * (2*hz/N) * [ C*slice.geometry
//                   + (2*hx)*V*G*(brdf(wi)*wL - C) ].
//
// wL=power_weight(N*lp, pdf_brdf), lp=dist^2/(wi.y*light_area) in solid
// angle. Skip the residual evaluation if V=0; never clamp negative residuals.
// Conditioning on z, the expectation of the second term subtracts exactly
// the first term's control. What remains is the original full, MIS-weighted
// BRDF integral, including GGX and the direction-dependent diffuse Fresnel
// factor on felt. Do not replace it by albedo times the geometry integral.
// Keep the complementary BSDF-sampled lamp-hit weight (same N and lp),
// point light, indirect bounces and delta hits unchanged. No extra area NEE
// sample on top. Ineligible vertices use the original shadow-ray estimator.

enum class AnalyticMode : int { Off = 0, All = 1, Penumbra = 2, Hybrid = 3 };

struct PenumbraHint {
    AnalyticMode mode = AnalyticMode::Off;
    uint16_t blocker_mask = 0xffffu;
    uint16_t contact_mask = 0xffffu;
    bool certified_cell = false;
    bool clipped_cell = false;
    uint16_t primary_ball_mask = 0xffffu;
    float rx0 = 0.f, rx1 = 0.f, rz0 = 0.f, rz1 = 0.f;
};

#endif
