#ifndef ACG_FAR_RAIL_FILTER_H
#define ACG_FAR_RAIL_FILTER_H

// This pass runs after rendering on the final RGB8 image. It only touches a
// conservative top-surface region of the far long rail, so the filtered run
// keeps exactly the same primary-sample budget as its input render.
struct FarRailFilter {
    struct Span { int first,last; }; // last is exclusive
    Span spans[acg_scene_detail::static_scene_capacity+10]{};
    int span_count=0,top=0,bottom=0;
};
constexpr float far_rail_ball_radius=.080f;

inline bool far_rail_sight_clear(float x,float support) {
    using namespace acg_scene_detail;
    const float index=std::floor(x/.3175f+.5f);
    const float distance=std::fabs(x-index*.3175f);
    const bool has_sight=index!=0.f && std::fabs(index)<=3.f;
    // Exclude the full projected marker columns. This is conservative across
    // the rail's vertical extent and includes both filter taps.
    return !has_sight || distance>.010f+support;
}

inline FarRailFilter make_far_rail_filter(int w,int h,float pitch) {
    using namespace acg_scene_detail;
    FarRailFilter filter;
    if(w<3 || h<1 || w>8192 || h>8192 || !(pitch>0 && pitch<=.010f)) return filter;
    const float pad=.5f*pitch+camera_aperture+.001f;
    for(int y=0;y<h;++y) {
        const float raster=camera_plane(.5f,y+.5f,w,h,pitch).z;
        const float rail_coordinate=-(raster+camera_sin*(rail_top-radius))/camera_cos;
        const float nominal_coordinate=-raster/camera_cos;
        constexpr float trim=.012f;
        if(rail_coordinate>rail_z-rail_half_width+trim+pad/camera_cos &&
           rail_coordinate<rail_z+rail_half_width-trim-pad/camera_cos &&
           nominal_coordinate>table_nose_z+.035f &&
           nominal_coordinate<table_nose_z+rail_width+.004f) {
            if(!filter.bottom) filter.top=y;
            filter.bottom=y+1;
        }
    }
    if(!filter.bottom) return filter;

    const float support=pad+pitch;
    auto eligible=[&](int x) {
        if(x==w-1) return false;
        const float point=camera_plane(x+.5f,.5f,w,h,pitch).x;
        const float abs_x=std::fabs(point);
        if(!(abs_x>pocket_bound+.025f+support &&
             abs_x<pocket_x-pocket_bound-.055f-support)) return false;
        if(!far_rail_sight_clear(point,support)) return false;
        const auto& scene=room();
        for(int i=0;i<scene.size;++i) {
            const Prim& primitive=scene.p[i];
            if(primitive.shape==Screen &&
               point>=primitive.box.a.x-support && point<=primitive.box.b.x+support)
                return false;
        }
        return true;
    };

    int first=0;
    for(int x=1;x<w;++x) {
        if(eligible(x)) {
            if(!first) first=x;
        } else if(first) {
            if(filter.span_count==int(sizeof(filter.spans)/sizeof(filter.spans[0]))) return {};
            filter.spans[filter.span_count++]={first,x};
            first=0;
        }
    }
    return filter;
}

inline bool far_rail_filter_row(int y,int w,int h,float pitch,const acg_scene_detail::Balls& balls) {
    using namespace acg_scene_detail;
    const float z=camera_plane(.5f,y+.5f,w,h,pitch).z/camera_cos;
    // Keep a whole projected row untouched near any ball, including its
    // projected support. This avoids mixing a rail pixel with a ball edge.
    for(const Vec center:balls.c)
        if(!(std::fabs(center.z-z)>far_rail_ball_radius+.002f)) return false;
    return true;
}

inline RGB8 blend_far_rail(RGB8 left,RGB8 center,RGB8 right) {
    constexpr int edge=12;
    const auto close=[](unsigned char a,unsigned char b) {
        return std::abs(int(a)-int(b))<=edge;
    };
    if(!(close(left.r,center.r) && close(left.g,center.g) && close(left.b,center.b) &&
         close(right.r,center.r) && close(right.g,center.g) && close(right.b,center.b)))
        return center;
    const auto mean=[](unsigned char a,unsigned char b,unsigned char c) {
        return static_cast<unsigned char>((int(a)+2*int(b)+int(c)+2)/4);
    };
    return {mean(left.r,center.r,right.r),mean(left.g,center.g, right.g),
            mean(left.b,center.b,right.b)};
}

inline void smooth_far_rail(RGB8* pixels,int w,int h,float pitch,
                            const acg_scene_detail::Balls& balls,
                            const FarRailFilter& filter) {
    if(!filter.span_count) return;
    for(int y=filter.top;y<filter.bottom;++y) {
        if(!far_rail_filter_row(y,w,h,pitch,balls)) continue;
        RGB8* row=pixels+size_t(y)*w;
        for(int j=0;j<filter.span_count;++j) {
            const auto span=filter.spans[j];
            RGB8 left=row[span.first-1],center=row[span.first];
            for(int x=span.first;x<span.last;++x) {
                const RGB8 right=row[x+1];
                row[x]=blend_far_rail(left,center,right);
                left=center;
                center=right;
            }
        }
    }
}

#endif
