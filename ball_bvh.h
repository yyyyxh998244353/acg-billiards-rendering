#ifndef ACG_BALL_BVH_H_INCLUDED
#define ACG_BALL_BVH_H_INCLUDED

// Include inside acg_scene_detail after sphere_t. Build on the host, then
// upload the tree alongside the matching Balls snapshot. No host pointers.
struct BallBVH {
    static constexpr int slot_count=16, node_count=2*slot_count-1;
    static_assert(node_count<=127,"BallBVH escape offsets must fit in int8_t");
#ifdef ACG_PACKED_ROOM
    PackedNode box[node_count];
    bool packed_safe;
#else
    Box box[node_count];
#endif
    int8_t tag[node_count]; // leaf: original slot; internal: negated subtree end (exclusive)
};

namespace ball_bvh_detail {
#ifdef ACG_PACKED_ROOM
ACG_HD inline PackedNode store_box(Box b) {
    return {{b.a.x,b.a.y,b.a.z,0.f},{b.b.x,b.b.y,b.b.z,0.f}};
}

ACG_HD inline Box load_box(const PackedNode& b) {
    return {{b.lower[0],b.lower[1],b.lower[2]},{b.upper[0],b.upper[1],b.upper[2]}};
}

#else
ACG_HD inline Box store_box(Box b) { return b; }
ACG_HD inline Box load_box(const Box& b) { return b; }
#endif

constexpr bool verify_ball_surface_radii_bounded() {
    for(int s=0;s<BallBVH::slot_count;++s) {
        for(int st=0;st<=2;++st) {
            if(!(ball_surface_radius(s,st)<=radius))
                return false;
        }
    }
    return true;
}
static_assert(verify_ball_surface_radii_bounded(),
              "ball_surface_radius(slot, stage) must never exceed nominal radius / BallBVH leaf bounds");

inline Box bounds(Vec c) {
    const Vec pad=grey(radius+eps);
    return {c-pad,c+pad};
}

inline void store_leaf(BallBVH& tree,int node,Vec center) {
    const Box box=bounds(center);
    tree.box[node]=store_box(box);
#ifdef ACG_PACKED_ROOM
    // Ordered unions can hide a NaN in a descendant. Check each leaf so
    // packed_full_ray also guarantees finite products at internal nodes.
    tree.packed_safe=tree.packed_safe &&
        box.a.x>=-0x1p59f && box.a.y>=-0x1p59f && box.a.z>=-0x1p59f &&
        box.b.x<= 0x1p59f && box.b.y<= 0x1p59f && box.b.z<= 0x1p59f;
#endif
}

// Split the longest centroid extent at the median. Sorting the tiny index
// ranges in place never moves centers (slot identity is used by shading).
inline void build_range(BallBVH &tree,const Balls &balls,int node,uint8_t *slots,int count) {
    if(count==1) {
        tree.tag[node]=int8_t(slots[0]);
        store_leaf(tree,node,balls.c[slots[0]]);
        return;
    }
    Vec c=balls.c[slots[0]];
    Box centers={c,c};
    for(int i=1;i<count;++i) {
        c=balls.c[slots[i]];
        centers=unite(centers,{c,c});
    }
    Vec d=centers.b-centers.a;
    int ax=d.x>=d.y?0:1;
    if(d.z>axis(d,ax)) ax=2;
    for(int i=1;i<count;++i) {
        uint8_t slot=slots[i];
        float key=axis(balls.c[slot],ax);
        int j=i;
        while(j>0 && axis(balls.c[slots[j-1]],ax)>key) { slots[j]=slots[j-1]; --j; }
        slots[j]=slot;
    }
    // A subtree of k leaves occupies exactly 2*k-1 contiguous nodes.
    int half=count/2,left=node+1,right=left+(2*half-1);
    tree.tag[node]=int8_t(-(node+2*count-1));
    build_range(tree,balls,left,slots,half);
    build_range(tree,balls,right,slots+half,count-half);
    tree.box[node]=store_box(unite(load_box(tree.box[left]),load_box(tree.box[right])));
}
} // namespace ball_bvh_detail

inline void build_ball_bvh(BallBVH &tree,const Balls &balls) {
    uint8_t slots[BallBVH::slot_count];
    for(int i=0;i<BallBVH::slot_count;++i) slots[i]=uint8_t(i);
#ifdef ACG_PACKED_ROOM
    tree.packed_safe=true;
#endif
    ball_bvh_detail::build_range(tree,balls,0,slots,BallBVH::slot_count);
}

// Requires a previously built tree. Reverse preorder visits both children
// before their parent, so arbitrary ball motion needs no sort or scratch.
inline void refit_ball_bvh(BallBVH &tree,const Balls &balls) {
#ifdef ACG_PACKED_ROOM
    tree.packed_safe=true;
#endif
    for(int i=BallBVH::node_count-1;i>=0;--i) {
        int tag=tree.tag[i];
        if(tag>=0) ball_bvh_detail::store_leaf(tree,i,balls.c[tag]);
        else {
            int left=i+1;
            int right=tree.tag[left]<0?-tree.tag[left]:left+1;
            using namespace ball_bvh_detail;
            tree.box[i]=store_box(unite(load_box(tree.box[left]),load_box(tree.box[right])));
        }
    }
}

struct BallBVHQuality {
    float sibling_overlap_sa=0.f;
    float root_sa=0.f;
    float overlap_ratio=0.f; // Heuristic: summed sibling intersection-box surface area normalized by root SA.
};

namespace ball_bvh_detail {
inline float surface_area(Box b) {
    const Vec d=b.b-b.a;
    if(!(d.x>0.f && d.y>0.f && d.z>0.f)) return 0.f;
    return 2.f*(d.x*d.y+d.y*d.z+d.z*d.x);
}

inline float overlap_surface_area(Box a,Box b) {
    const float dx=lo(a.b.x,b.b.x)-hi(a.a.x,b.a.x);
    if(!(dx>0.f)) return 0.f;
    const float dy=lo(a.b.y,b.b.y)-hi(a.a.y,b.a.y);
    if(!(dy>0.f)) return 0.f;
    const float dz=lo(a.b.z,b.b.z)-hi(a.a.z,b.a.z);
    if(!(dz>0.f)) return 0.f;
    return 2.f*(dx*dy+dy*dz+dz*dx);
}

// Exact sweep Surface Area Heuristic (SAH) split across all 3 axes for up to 16 spheres.
// Evaluates C(split) = SA(B_L) * N_L + SA(B_R) * N_R in double precision at every candidate partition.
inline double surface_area_d(Box b) {
    const double dx = double(b.b.x) - double(b.a.x);
    const double dy = double(b.b.y) - double(b.a.y);
    const double dz = double(b.b.z) - double(b.a.z);
    if(!(dx>0.0 && dy>0.0 && dz>0.0)) return 0.0;
    return 2.0*(dx*dy + dy*dz + dz*dx);
}

inline void build_range_sah(BallBVH &tree,const Balls &balls,int node,uint8_t *slots,int count) {
    if(count==1) {
        tree.tag[node]=int8_t(slots[0]);
        store_leaf(tree,node,balls.c[slots[0]]);
        return;
    }
    bool all_finite=true;
    for(int i=0;i<count;++i) {
        const Vec c=balls.c[slots[i]];
        if(!(isfinite(c.x) && isfinite(c.y) && isfinite(c.z))) { all_finite=false; break; }
    }
    uint8_t best_order[BallBVH::slot_count];
    int best_half=count/2;
    double best_cost=1e300;
    bool found_finite=false;
    if(all_finite) {
        for(int ax=0;ax<3;++ax) {
            uint8_t order[BallBVH::slot_count];
            for(int i=0;i<count;++i) order[i]=slots[i];
            for(int i=1;i<count;++i) {
                const uint8_t s=order[i];
                const float key=axis(balls.c[s],ax);
                int j=i;
                while(j>0 && axis(balls.c[order[j-1]],ax)>key) { order[j]=order[j-1]; --j; }
                order[j]=s;
            }
            Box prefix[BallBVH::slot_count], suffix[BallBVH::slot_count];
            prefix[0]=bounds(balls.c[order[0]]);
            for(int i=1;i<count;++i) prefix[i]=unite(prefix[i-1],bounds(balls.c[order[i]]));
            suffix[count-1]=bounds(balls.c[order[count-1]]);
            for(int i=count-2;i>=0;--i) suffix[i]=unite(bounds(balls.c[order[i]]),suffix[i+1]);
            for(int half=1;half<count;++half) {
                const double sa_l=surface_area_d(prefix[half-1]);
                const double sa_r=surface_area_d(suffix[half]);
                const double cost=sa_l*double(half)+sa_r*double(count-half);
                if(!isfinite(cost)) continue;
                if(!found_finite || cost<best_cost) {
                    found_finite=true;
                    best_cost=cost;
                    best_half=half;
                    for(int i=0;i<count;++i) best_order[i]=order[i];
                }
            }
        }
    }
    if(found_finite) {
        for(int i=0;i<count;++i) slots[i]=best_order[i];
    }
    const int half=best_half, left=node+1, right=left+(2*half-1);
    tree.tag[node]=int8_t(-(node+2*count-1));
    build_range_sah(tree,balls,left,slots,half);
    build_range_sah(tree,balls,right,slots+half,count-half);
    tree.box[node]=store_box(unite(load_box(tree.box[left]),load_box(tree.box[right])));
}
} // namespace ball_bvh_detail

inline void build_ball_bvh_sah(BallBVH &tree,const Balls &balls) {
    uint8_t slots[BallBVH::slot_count];
    for(int i=0;i<BallBVH::slot_count;++i) slots[i]=uint8_t(i);
#ifdef ACG_PACKED_ROOM
    tree.packed_safe=true;
#endif
    ball_bvh_detail::build_range_sah(tree,balls,0,slots,BallBVH::slot_count);
}

// Compute expected SAH cost normalized by root surface area:
// sum_{internal} (SA(B_i)/SA(B_0)) * c_trav + sum_{leaf} (SA(B_l)/SA(B_0)) * c_isect.
inline float bvh_sah_cost(const BallBVH &tree,float c_trav=1.f,float c_isect=1.f) {
    using namespace ball_bvh_detail;
    const float root_sa=surface_area(load_box(tree.box[0]));
    if(!(root_sa>0.f)) return 0.f;
    float cost=0.f;
    for(int i=0;i<BallBVH::node_count;++i) {
        const float sa=surface_area(load_box(tree.box[i]));
        cost+=(tree.tag[i]>=0?c_isect:c_trav)*(sa/root_sa);
    }
    return cost;
}

// Heuristic: summed sibling intersection-box surface area normalized by root surface area.
// Used as a cheap rebuild trigger (not an exact ray traversal probability, since rays can
// intersect disjoint sibling boxes sequentially without intersecting their overlap volume).
inline BallBVHQuality bvh_sibling_overlap(const BallBVH &tree) {
    using namespace ball_bvh_detail;
    const float root_sa=surface_area(load_box(tree.box[0]));
    float overlap=0.f;
    for(int i=0;i<BallBVH::node_count;++i) {
        if(tree.tag[i]>=0) continue;
        const int left=i+1;
        const int right=tree.tag[left]<0?-tree.tag[left]:left+1;
        overlap+=overlap_surface_area(load_box(tree.box[left]),load_box(tree.box[right]));
    }
    const float ratio=root_sa>0.f?overlap/root_sa:0.f;
    return {overlap,root_sa,ratio};
}

// Refit the existing topology, then rebuild if sibling-box overlap exceeds threshold.
// Returns true if a full rebuild was triggered.
inline bool refit_or_rebuild_ball_bvh(BallBVH &tree,const Balls &balls,float overlap_threshold,
                                      float *overlap_before=nullptr,float *overlap_after=nullptr,
                                      bool use_sah=false) {
    refit_ball_bvh(tree,balls);
    const BallBVHQuality q=bvh_sibling_overlap(tree);
    if(overlap_before) *overlap_before=q.overlap_ratio;
    if(!(q.overlap_ratio<=overlap_threshold)) {
        if(use_sah) build_ball_bvh_sah(tree,balls);
        else build_ball_bvh(tree,balls);
        if(overlap_after) *overlap_after=bvh_sibling_overlap(tree).overlap_ratio;
        return true;
    }
    if(overlap_after) *overlap_after=q.overlap_ratio;
    return false;
}

namespace ball_bvh_detail {
template<bool NeedNormal,class Slabs>
ACG_HD inline bool intersect(const BallBVH &tree,const Balls &balls,Ray r,int stage,float t0,Hit &h,
                             const Slabs& overlaps_node) {
    const float limit=h.t;
    static_assert(BallBVH::slot_count>1,"The ball BVH root must be internal");
#ifdef ACG_COUNT_TRAVERSAL
    ++ball_counters.boxes;
#endif
    if(!overlaps_node(tree.box[0],limit)) return false;
    float best=limit;
    int slot=BallBVH::slot_count;
    for(int i=1;i<BallBVH::node_count;) {
        int tag=tree.tag[i];
#ifdef ACG_COUNT_TRAVERSAL
        ++ball_counters.boxes;
#endif
        if(!overlaps_node(tree.box[i],best)) { i=tag<0?-tag:i+1; continue; }
        if(tag>=0) {
#ifdef ACG_COUNT_TRAVERSAL
            ++ball_counters.spheres;
#endif
            // sphere_t has a strict upper bound. Use the incoming limit here
            // so a later leaf can still win an exact-distance tie by slot.
            float t;
            if(sphere_t(r,balls.c[tag],ball_surface_radius(tag,stage),t0,limit,t) &&
               (t<best || (t==best && tag<slot))) { best=t; slot=tag; }
        }
        ++i;
    }
    if(slot==BallBVH::slot_count) return false;
    record(h,best,NeedNormal?unit((r.o-balls.c[slot])+r.d*best):Vec{},Ball,slot);
    return true;
}

template<class Slabs>
ACG_HD inline bool any_hit(const BallBVH &tree,const Balls &balls,Ray r,int stage,float t0,float limit,
                           const Slabs& overlaps_node) {
    static_assert(BallBVH::slot_count>1,"The ball BVH root must be internal");
#ifdef ACG_COUNT_TRAVERSAL
    ++ball_counters.boxes;
#endif
    if(!overlaps_node(tree.box[0],limit)) return false;
    for(int i=1;i<BallBVH::node_count;) {
        int tag=tree.tag[i];
#ifdef ACG_COUNT_TRAVERSAL
        ++ball_counters.boxes;
#endif
        if(!overlaps_node(tree.box[i],limit)) { i=tag<0?-tag:i+1; continue; }
        if(tag>=0) {
#ifdef ACG_COUNT_TRAVERSAL
            ++ball_counters.spheres;
#endif
            float t;
            if(sphere_t(r,balls.c[tag],ball_surface_radius(tag,stage),t0,limit,t)) return true;
        }
        ++i;
    }
    return false;
}
#ifdef ACG_PACKED_ROOM
template<bool NeedNormal>
ACG_HD ACG_NOINLINE inline bool intersect_scalar(const BallBVH &tree,const Balls &balls,
                                                 const Ray &r,Vec inv,int stage,float t0,Hit &h) {
    return intersect<NeedNormal>(tree,balls,r,stage,t0,h,
        [&](const auto& bounds,float best) {
            return overlaps(load_box(bounds),r,inv,t0,best);
        });
}

ACG_HD ACG_NOINLINE inline bool any_hit_scalar(const BallBVH &tree,const Balls &balls,
                                               const Ray &r,Vec inv,int stage,float t0,float limit) {
    return any_hit(tree,balls,r,stage,t0,limit,
        [&](const auto& bounds,float best) {
            return overlaps(load_box(bounds),r,inv,t0,best);
        });
}
#endif
} // namespace ball_bvh_detail

// inv=invdir(r.d); r.d is unit length as required by sphere_t. Return true
// only for a ball strictly inside (t0, h.t); leave all of h alone on miss.
template<bool NeedNormal=true>
ACG_HD inline bool intersect_ball_bvh(const BallBVH &tree,const Balls &balls,Ray r,Vec inv,
                                      int stage,float t0,Hit &h
#ifdef ACG_PACKED_ROOM
                                      ,const PackedSlabs* shared=nullptr
#endif
                                      ) {
#ifdef ACG_PACKED_ROOM
    if(tree.packed_safe) {
        if(shared)
            return ball_bvh_detail::intersect<NeedNormal>(tree,balls,r,stage,t0,h,*shared);
        if(packed_full_ray(r.o,inv) && !isnan(t0) && !isnan(h.t))
            return ball_bvh_detail::intersect<NeedNormal>(tree,balls,r,stage,t0,h,PackedSlabs{r.o,inv,t0});
    }
    return ball_bvh_detail::intersect_scalar<NeedNormal>(tree,balls,r,inv,stage,t0,h);
#else
    return ball_bvh_detail::intersect<NeedNormal>(tree,balls,r,stage,t0,h,
        [&](const auto& bounds,float best) {
            return overlaps(ball_bvh_detail::load_box(bounds),r,inv,t0,best);
        });
#endif
}

ACG_HD inline bool any_hit_ball_bvh(const BallBVH &tree,const Balls &balls,Ray r,Vec inv,
                                    int stage,float t0,float limit
#ifdef ACG_PACKED_ROOM
                                    ,const PackedSlabs* shared=nullptr
#endif
                                    ) {
#ifdef ACG_PACKED_ROOM
    if(tree.packed_safe) {
        if(shared)
            return ball_bvh_detail::any_hit(tree,balls,r,stage,t0,limit,*shared);
        if(packed_full_ray(r.o,inv) && !isnan(t0) && !isnan(limit))
            return ball_bvh_detail::any_hit(tree,balls,r,stage,t0,limit,PackedSlabs{r.o,inv,t0});
    }
    return ball_bvh_detail::any_hit_scalar(tree,balls,r,inv,stage,t0,limit);
#else
    return ball_bvh_detail::any_hit(tree,balls,r,stage,t0,limit,
        [&](const auto& bounds,float best) {
            return overlaps(ball_bvh_detail::load_box(bounds),r,inv,t0,best);
        });
#endif
}

#endif // ACG_BALL_BVH_H_INCLUDED
