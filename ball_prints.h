#ifndef ACG_BALL_PRINTS_H_INCLUDED
#define ACG_BALL_PRINTS_H_INCLUDED

// Included within acg_scene_detail. All inks are linear RGB under one clear coat.
ACG_HD inline float print_disk(float x,float y,float radius,float feather) {
    return clamp(.5f+(radius*radius-x*x-y*y)/(2*radius*feather),0,1);
}

ACG_HD inline float print_box(float x,float y,float width,float height,float feather) {
    return clamp(.5f+lo(width-fabsf(x),height-fabsf(y))/feather,0,1);
}

ACG_HD inline float print_ring(float x,float y,float radius,float thickness,float feather) {
    const float offset=fabsf(x*x+y*y-radius*radius);
    return clamp(.5f+(thickness-offset/(2*radius))/feather,0,1);
}

ACG_HD inline Vec printed_enamel(int number,Vec rolling_normal,float footprint) {
    // Repeat the face around the ball. Fade at the edge of each print.
    const Vec n={rolling_normal.x,
                 camera_cos*rolling_normal.y+camera_sin*rolling_normal.z,
                 camera_cos*rolling_normal.z-camera_sin*rolling_normal.y};
    const float ax=fabsf(n.x),ay=fabsf(n.y),az=fabsf(n.z);
    float x=n.x,v=n.y<0?-n.z:n.z;
    float separation=ay-hi(ax,az);
    if(ax>ay && ax>=az) {
        x=n.x<0?n.z:-n.z;
        v=-n.y;
        separation=ax-hi(ay,az);
    } else if(az>ay) {
        x=n.z<0?-n.x:n.x;
        v=-n.y;
        separation=az-hi(ax,ay);
    }
    const float feather=hi(.016f,footprint);
    const float edge=print_disk(x,v,.94f,feather)*clamp(separation/.15f,0,1);
    const float f=1.18f*feather;
    x*=1.18f;
    v*=1.18f;
    constexpr Vec ink={.009f,.016f,.026f},cream={.94f,.89f,.76f};
    Vec base,color;
    switch(number) {
        case 1: { // Bulging, sideways-looking frog eyes.
            base={.98f,.65f,.027f};
            const float eye=fabsf(x)-.35f;
            color=mix(base,ink,print_disk(eye,(v+.17f)*.78f,.343f,f));
            color=mix(color,cream,print_disk(eye,(v+.17f)*.82f,.294f,f));
            const float iris=fabsf(x-.098f)-.35f;
            color=mix(color,{.21f,.56f,.09f},print_disk(iris,v+.15f,.173f,f));
            color=mix(color,ink,print_disk(iris-.018f,v+.15f,.117f,f));
            color=mix(color,cream,print_disk(iris+.038f,v+.217f,.047f,f));
            const float smile=print_disk(x,(v-.28f)*1.9f,.47f,f)*
                clamp(.5f+(v-.15f)/f,0,1);
            color=mix(color,ink,smile);
            color=mix(color,{.94f,.21f,.20f},smile*print_disk(x,v-.45f,.245f,f));
            break;
        }
        case 2: { // Pixel ghost.
            base={.025f,.055f,.29f};
            const float u=floorf(7*(x+.06f))/7;
            const float w=floorf(7*v)/7;
            const float head=print_disk(u,w+.12f,.60f,f);
            const float skirt=print_box(x,v-.20f,.59f,.34f,f)*
                clamp(.5f+(.48f-.16f*fract(3*(x+.6f))-v)/f,0,1);
            color=mix(base,{.79f,.67f,1},hi(head,skirt));
            color=mix(color,cream,print_box(fabsf(x)-.22f,v+.12f,.12f,.18f,f));
            color=mix(color,ink,print_box(fabsf(x-.055f)-.22f,v+.11f,.064f,.10f,f));
            break;
        }
        case 3: { // Strawberry milk.
            base={.96f,.40f,.53f};
            const float fruit=print_disk(x*(1+.49f*hi(0,v)),(v-.09f)*.88f,.64f,f);
            const float seed=print_disk(fract(3.9f*x+2.1f*v)-.5f,(fract(3.35f*v)-.5f)*.68f,.12f,4*f);
            color=mix(base,mix({.83f,.046f,.095f},cream,seed*.68f),fruit);
            const float leaf=print_disk(x*1.3f+(v+.40f)*.64f,(v+.45f)*2.85f,.34f,f);
            color=mix(color,{.095f,.53f,.13f},leaf);
            break;
        }
        case 4: { // Purple spiral.
            base={.26f,.063f,.51f};
            const float r=sqrtf(x*x+v*v);
            const float phase=13*r-2*atan2f(v,x);
            color=mix(base,{.72f,.33f,.97f},clamp(.5f+sinf(phase)/hi(.15f,24*f),0,1));
            break;
        }
        case 5: { // Fried egg.
            base={.028f,.084f,.12f};
            const float edge_x=x-.061f*sinf(7*v);
            const float edge_y=v-.071f*sinf(5*x);
            color=mix(base,cream,print_disk(edge_x*.93f,edge_y,.77f,f));
            color=mix(color,{.96f,.52f,.015f},print_disk(x+.11f,v-.07f,.41f,f));
            color=mix(color,{1,.83f,.29f},print_disk(x+.21f,(v+.075f)*1.6f,.16f,f));
            break;
        }
        case 7: { // Checkerboard.
            base={.023f,.38f,.55f};
            const float u=4.25f*x,w=4.25f*v;
            const float a=fract(u),b=fract(w);
            const float boundary=lo(lo(a,1-a),lo(b,1-b));
            const float footprint=4.25f*f;
            const float coverage=texture_band(pi*footprint)*clamp(boundary/footprint,0,1);
            const bool light=fract(.5f*(floorf(u)+floorf(w)))>.25f;
            color=mix(base,cream,.46f+.46f*(light?coverage:-coverage));
            break;
        }
        case 9: { // Two eyes looking off to the side.
            base={.91f,.40f,.025f};
            const float eye=fabsf(x)-.33f;
            color=mix(base,cream,print_disk(eye,(v+.14f)*.72f,.259f,f));
            color=mix(color,ink,print_disk(fabsf(x-.095f)-.33f,v+.05f,.143f,f));
            color=mix(color,cream,print_disk(fabsf(x-.074f)-.33f,v+.109f,.037f,f));
            color=mix(color,ink,print_box(x+.06f,v-.38f-.11f*x,.33f,.035f,f));
            break;
        }
        case 10: { // Little traffic cone.
            base={.16f,.038f,.024f};
            const float cone=clamp(.5f+(.08f+.48f*(v+.63f)-fabsf(x))/f,0,1)*print_box(x,v+.064f,.65f,.56f,f);
            const float stripe=print_box(x,v+.13f,.38f,.092f,f)+print_box(x,v-.17f,.45f,.088f,f);
            color=mix(base,mix({.99f,.21f,.025f},cream,stripe),cone);
            color=mix(color,{.97f,.16f,.028f},print_box(x,v-.53f,.61f,.09f,f));
            break;
        }
        case 11: { // Loading ring with a bright leading dash.
            base={.043f,.19f,.42f};
            const float angle=atan2f(v,x);
            const float dash=clamp(.5f+(.34f-fabsf(fract(angle*(3/pi))-.5f))/hi(f,.04f),0,1);
            color=mix(base,cream,print_ring(x,v,.57f,.125f,f)*dash*(.55f+.45f*fract(angle/(2*pi)+1)));
            break;
        }
        case 12: { // Flower sticker.
            base={.59f,.21f,.42f};
            const float r2=x*x+v*v;
            const float flowers=.53f+.17f*cosf(5*atan2f(v,x));
            color=mix(base,{.98f,.70f,.84f},clamp(.5f+(flowers*flowers-r2)/f,0,1));
            color=mix(color,{.99f,.65f,.045f},print_disk(x,v,.225f,f));
            break;
        }
        case 13: { // Shark grin.
            base={.14f,.37f,.54f};
            const float mouth=print_disk(x,(v-.19f)*1.45f,.64f,f);
            color=mix(base,ink,mouth);
            const float tooth=fabsf(2*fract(3.7f*x+.5f)-1);
            color=mix(color,cream,mouth*clamp(.5f+(fabsf(v-.19f)-.20f*tooth-.12f)/f,0,1));
            color=mix(color,ink,print_disk(fabsf(x)-.44f,v+.34f,.094f,f));
            break;
        }
        case 14: { // Saturn and a few stars.
            base={.105f,.067f,.23f};
            const float ring=print_ring(x,(v+.38f*x)*2.5f,.70f,.055f,2*f);
            color=mix(base,{.95f,.67f,.33f},ring);
            const float planet=print_disk(x,v,.43f,f);
            color=mix(color,{.73f,.30f,.34f},planet);
            color=mix(color,{.95f,.67f,.33f},ring*clamp(.5f+(v+.38f*x)/f,0,1));
            color=mix(color,cream,print_disk(x-.61f,v+.47f,.062f,f));
            color=mix(color,cream,print_disk(x+.57f,v-.49f,.049f,f));
            break;
        }
        default: { // Five on a red die.
            base={.60f,.034f,.052f};
            const float pip=hi(print_disk(x,v,.132f,f),print_disk(fabsf(x)-.40f,fabsf(v)-.40f,.135f,f));
            color=mix(base,cream,pip);
            break;
        }
    }
    return mix(base,color,edge);
}

#endif
