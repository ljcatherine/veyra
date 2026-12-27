#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
typedef struct {
    q36_gpu_tensor *k[MUSE_LAYERS], *v[MUSE_LAYERS];
    q36_gpu_tensor *x, *norm, *tmp, *q, *key, *value, *gate, *up, *mid;
    q36_gpu_tensor *rope, *packed, *partials, *logits;
    struct muse_draft *draft;
    unsigned kb, vb, cap, ring, batch, written, kind;
    unsigned prompt, saved_written;
    float *kept_logits; /* after the prompt's last token, if logits_at is its end: q36_session_keep() */
    unsigned logits_at;
    unsigned char *saved;
} muse_gpu;

#include "q36_muse_dflash.inc"

static void muse_gpu_free(muse_gpu *g) {
    for (int i=0;i<MUSE_LAYERS;i++) {
        q36_gpu_tensor_free(g->k[i]);
        q36_gpu_tensor_free(g->v[i]);
    }
    q36_gpu_tensor_free(g->x);
    q36_gpu_tensor_free(g->norm);
    q36_gpu_tensor_free(g->tmp);
    q36_gpu_tensor_free(g->q);
    q36_gpu_tensor_free(g->key);
    q36_gpu_tensor_free(g->value);
    q36_gpu_tensor_free(g->gate);
    q36_gpu_tensor_free(g->up);
    q36_gpu_tensor_free(g->mid);
    q36_gpu_tensor_free(g->rope);
    q36_gpu_tensor_free(g->packed);
    q36_gpu_tensor_free(g->partials);
    df_free(g->draft);
    free(g->saved);
    free(g->kept_logits);
    q36_gpu_tensor_free(g->logits);
    free(g);
}

/* Where the rows of the thirteen global layers live (VEYRA_MUSE_CACHE).
 * copy: a larger cache is made beside the old one and the rows are copied. whole: all of the context is taken when the
 * session is made. pieces: the addresses of all of it are taken then, and memory as the text grows, without a copy. */
enum { MUSE_COPY, MUSE_WHOLE, MUSE_PIECES };

static unsigned muse_cache_kind(void) {
    const char *kind=getenv("VEYRA_MUSE_CACHE");
    if (!kind || !*kind || !strcmp(kind,"copy")) return MUSE_COPY;
    if (!strcmp(kind,"pieces")) {
        if (q36_gpu_can_grow()) return MUSE_PIECES;
        fprintf(stderr,"veyra: this driver cannot add memory to a buffer, so the whole context is taken at once\n");
    } else if (strcmp(kind,"whole")) {
        fprintf(stderr,"veyra: VEYRA_MUSE_CACHE is copy, whole or pieces, not %s\n",kind);
        return MUSE_COPY;
    }
    return MUSE_WHOLE;
}

static unsigned muse_setting(const char *name,unsigned normal) {
    const char *text=getenv(name);
    const long value=text ? atol(text) : 0;
    return value>0 && value<=Q36_CONTEXT_MAX ? value : normal;
}

/* A kernel reads whole tiles, up to 64 rows past the last one written. */
enum { MUSE_BEYOND=64, MUSE_STEP=2048 };

static unsigned muse_rows_round(unsigned need,unsigned step,unsigned ctx) {
    const uint64_t rows=((uint64_t)need+MUSE_BEYOND+step-1)/step*step;
    return rows<ctx ? rows : ctx;
}

/* The global layers' tensors, and their bytes for this many rows. */
static unsigned muse_rows_list(const muse_gpu *g,unsigned rows,q36_gpu_tensor **t,uint64_t *bytes) {
    unsigned n=0;
    for (unsigned i=0;i<MUSE_LAYERS;i++) {
        if (muse_sliding(i)) continue;
        t[n]=g->k[i], bytes[n++]=(uint64_t)rows*g->kb;
        t[n]=g->v[i], bytes[n++]=(uint64_t)rows*g->vb;
    }
    return n;
}

static void muse_rows_count(muse_gpu *g,unsigned ctx) {
    q36_gpu_tensor *t[2*MUSE_LAYERS];
    uint64_t bytes[2*MUSE_LAYERS],rows=ctx;
    const unsigned n=muse_rows_list(g,1,t,bytes);
    for (unsigned i=0;i<n;i++) {
        const uint64_t have=q36_gpu_tensor_held(t[i])/bytes[i];
        if (have<rows) rows=have;
    }
    g->cap=rows>=ctx ? ctx : rows>MUSE_BEYOND ? rows-MUSE_BEYOND : 0;
}

static uint64_t muse_rows_more(const muse_gpu *g,unsigned rows) {
    q36_gpu_tensor *t[2*MUSE_LAYERS];
    uint64_t bytes[2*MUSE_LAYERS],more=0;
    const unsigned n=muse_rows_list(g,rows,t,bytes);
    for (unsigned i=0;i<n;i++) more+=q36_gpu_tensor_more(t[i],bytes[i]);
    return more;
}

/* Some memory stays free: the driver and the system take theirs while the model runs. */
static bool muse_room(uint64_t bytes) {
    const uint64_t have=vy_free_memory(NULL); /* 0 if nobody can say */
    return !have || have>=bytes+((uint64_t)muse_setting("VEYRA_MUSE_KEEP_MIB",128)<<20);
}

static bool muse_rows_take(muse_gpu *g,unsigned rows,unsigned ctx) {
    q36_gpu_tensor *t[2*MUSE_LAYERS];
    uint64_t bytes[2*MUSE_LAYERS];
    const unsigned n=muse_rows_list(g,rows,t,bytes);
    if (!muse_room(muse_rows_more(g,rows)) || !q36_gpu_tensors_grow(t,bytes,n)) return false;
    muse_rows_count(g,ctx);
    return true;
}

/* A round piece, or else no more than the text needs. */
static bool muse_rows_grow(muse_gpu *g,unsigned need,unsigned ctx) {
    return muse_rows_take(g,muse_rows_round(need,muse_setting("VEYRA_MUSE_PIECE",32768),ctx),ctx) ||
           muse_rows_take(g,muse_rows_round(need,MUSE_STEP,ctx),ctx);
}

static bool muse_rows_give(muse_gpu *g,unsigned rows,unsigned ctx) {
    q36_gpu_tensor *t[2*MUSE_LAYERS];
    uint64_t bytes[2*MUSE_LAYERS];
    const unsigned n=muse_rows_list(g,rows,t,bytes);
    const bool ok=q36_gpu_tensors_shrink(t,bytes,n);
    muse_rows_count(g,ctx);
    return ok;
}

/* The window layers never grow past their ring, so they get it at once unless a cache is copied into a larger one. */
static bool muse_cache_create(muse_gpu *g,unsigned ctx) {
    g->kind=muse_cache_kind();
    if (g->kind==MUSE_COPY) return true;
    for (unsigned i=0;i<MUSE_LAYERS;i++) {
        const uint64_t rows=muse_sliding(i) && ctx>g->ring ? g->ring : ctx;
        q36_gpu_tensor *(*take)(uint64_t)=g->kind==MUSE_PIECES && !muse_sliding(i) ? q36_gpu_tensor_alloc_growing :
                                                                                q36_gpu_tensor_alloc_uninitialized;
        if (!(g->k[i]=take(rows*g->kb)) || !(g->v[i]=take(rows*g->vb))) return false;
    }
    g->cap=ctx;
    return g->kind==MUSE_WHOLE || muse_rows_grow(g,0,ctx);
}

static muse_gpu *muse_gpu_create(const q36_engine *e,unsigned ctx) {
    muse_gpu *g=xcalloc(1,sizeof(*g));
    unsigned n=muse_batch(e->prefill_cap_override,ctx);
    g->batch=n;
    /* Store the entire batch before attention. The oldest query still
     * needs its full window when the newest key has wrapped around. */
    g->ring=MUSE_WINDOW+n-1;
    g->kb=q36_kv_cache_row_bytes(e->cache_type_k,MUSE_K);
    g->vb=q36_kv_cache_row_bytes(e->cache_type_v,MUSE_K);
#define ALLOC(name,bytes) if (!(g->name=q36_gpu_tensor_alloc_uninitialized(bytes))) goto fail
    ALLOC(x,4*n*MUSE_D);
    ALLOC(norm,4*n*MUSE_D);
    ALLOC(tmp,4*n*MUSE_D);
    ALLOC(q,4*n*MUSE_Q);
    ALLOC(key,4*n*MUSE_K);
    ALLOC(value,4*n*MUSE_K);
    ALLOC(gate,4*n*MUSE_F);
    ALLOC(up,4*n*MUSE_F);
    ALLOC(mid,4*n*MUSE_F);
    ALLOC(rope,4*n*MUSE_HD);
    ALLOC(packed,n*(MUSE_F/256)*Q36_VK_Q8_K_BYTES);
    uint64_t partial=muse_partial_bytes(n,ctx);
    if (q36_gpu_vy_muse_attn() && partial<q36_gpu_vy_muse_partials()) partial=q36_gpu_vy_muse_partials();
    ALLOC(partials,partial);
    unsigned width=e->dflash ? e->mtp_draft_tokens : 1;
    if (width>n) width=n;
    ALLOC(logits,4*MUSE_VOCAB*width);
    if (width>1 && !(g->draft=df_create(e,n,width))) goto fail;
    if (!muse_cache_create(g,ctx)) goto fail;
#undef ALLOC
    return g;
fail:
    muse_gpu_free(g);
    return NULL;
}

static bool muse_gpu_grow(q36_gpu_tensor **slot,uint64_t bytes,unsigned live) {
    if (q36_gpu_tensor_bytes(*slot)>=bytes) return true;
    q36_gpu_tensor *next=q36_gpu_tensor_alloc_uninitialized(bytes);
    if (!next) return false;
    if (*slot && live && (!q36_gpu_tensor_copy(next,0,*slot,0,live) || !q36_gpu_synchronize())) {
        q36_gpu_tensor_free(next);
        return false;
    }
    q36_gpu_tensor_free(*slot);
    *slot=next;
    return true;
}

/* The drafter's weights, rows and scratch have the size of a long text. Where that text no longer fits beside them it
 * goes on without drafts: the answer is the same, and a draft gains least where every step reads a long cache. */
static bool muse_draft_drop(q36_session *s) {
    muse_gpu *g=s->runtime;
    q36_engine *e=s->engine;
    if (!g->draft || e->live_sessions>1 || !q36_gpu_synchronize()) return false;
    df_free(g->draft);
    g->draft=NULL;
    if (g->saved) { /* the drafter's rows are the last of the saved ones */
        unsigned char *less=realloc(g->saved,muse_prompt_bytes(g->ring,g->kb+g->vb,false));
        if (less) g->saved=less;
    }
    if (!q36_gpu_forget_weights(e->mtp_model.map,e->mtp_model.size)) return false;
    fprintf(stderr,"veyra: this text needs the drafter's memory and goes on without drafts\n");
    return true;
}

/* A new text begins: what the last one needed is given back, and the drafter returns if both fit. */
static void muse_draft_return(q36_session *s,unsigned need) {
    muse_gpu *g=s->runtime;
    q36_engine *e=s->engine;
    if (g->kind!=MUSE_PIECES || g->draft || !e->dflash || e->live_sessions>1) return;
    const unsigned width=(unsigned)e->mtp_draft_tokens<g->batch ? (unsigned)e->mtp_draft_tokens : g->batch;
    const unsigned rows=muse_rows_round(need,MUSE_STEP,s->ctx_size);
    uint64_t sizes[81];
    unsigned count;
    if (width<2 || !muse_rows_give(g,rows,s->ctx_size)) return;
    const uint64_t bytes=df_sizes(e,sizes,&count)+4ull*(DF_L*((uint64_t)(DF_RING+g->batch-1)*DF_K+g->batch*MUSE_D)+
                                                       width*(DF_SCORE+DF_CONV+DF_RANK));
    if (!muse_room(bytes+muse_rows_more(g,rows))) return;
    if (df_stage(e) && (g->draft=df_create(e,g->batch,width))) {
        free(g->saved); /* made without room for the drafter's rows, and the text it was for is gone */
        g->saved=NULL;
        fprintf(stderr,"veyra: drafts are back\n");
    } else q36_gpu_forget_weights(e->mtp_model.map,e->mtp_model.size);
}

static bool muse_rows_reserve(q36_session *s,unsigned need) {
    do if (muse_rows_grow(s->runtime,need,s->ctx_size)) return true;
    while (muse_draft_drop(s));
    return false;
}

static bool muse_gpu_reserve(q36_session *s,unsigned need,unsigned live) {
    muse_gpu *g=s->runtime;
    if (g->cap>=need) return true;
    if (g->kind==MUSE_PIECES) return muse_rows_reserve(s,need);
    unsigned cap=(need+2047u)&~2047u;
    if (cap>(unsigned)s->ctx_size) cap=s->ctx_size;
    for (unsigned i=0;i<MUSE_LAYERS;i++) {
        unsigned n=muse_sliding(i) && cap>g->ring ? g->ring : cap;
        if (!muse_gpu_grow(&g->k[i],n*g->kb,live*g->kb) ||
            !muse_gpu_grow(&g->v[i],n*g->vb,live*g->vb)) return false;
    }
    g->cap=cap;
    return true;
}

static unsigned muse_ring_start(const muse_gpu *g,unsigned written) {
    /* A query needs the preceding MUSE_WINDOW-1 keys in every sliding layer. */
    return written<=g->ring ? 0 : written-g->batch;
}

static bool muse_ring_copy(q36_gpu_tensor *t,unsigned char **p,unsigned bytes,bool restore) {
    bool ok=restore ? q36_gpu_tensor_write(t,0,*p,bytes) : q36_gpu_tensor_read(t,0,*p,bytes);
    *p+=bytes;
    return ok;
}

/* Full-attention rows survive decode. Only the sliding layers can lose
 * the end of the prompt when a client omits the model's private turns.
 * Copy their physical rows once, just before decode would overwrite them. */
static bool muse_prompt_rings(muse_gpu *g,bool restore) {
    unsigned rows=g->prompt<g->ring ? g->prompt : g->ring;
    unsigned draft_rows=g->prompt<g->ring+DF_MAX ? g->prompt : g->ring+DF_MAX;
    if (!g->saved) {
        g->saved=malloc(muse_prompt_bytes(g->ring,g->kb+g->vb,g->draft!=NULL));
        if (!g->saved) return false;
    }
    unsigned char *p=g->saved;
    for (unsigned i=0;i<MUSE_LAYERS;i++) {
        if (!muse_sliding(i)) continue;
        if (!muse_ring_copy(g->k[i],&p,rows*g->kb,restore) ||
            !muse_ring_copy(g->v[i],&p,rows*g->vb,restore)) return false;
    }
    if (g->draft) for (unsigned i=0;i<DF_L;i++)
        if (!muse_ring_copy(g->draft->kv[i],&p,4*draft_rows*DF_K,restore)) return false;
    return true;
}

static bool muse_gpu_attention(muse_gpu *g,const q36_engine *e,unsigned i,unsigned pos,unsigned n) {
    unsigned ring=muse_sliding(i) ? g->ring : 0;
    unsigned kt=e->cache_type_k, vt=e->cache_type_v;
    /* The aligned layout saves key loads on long spans. The 2K window
     * is faster to decode in the original block layout. */
    bool vy=vt==Q36_KV_CACHE_Q4_0 && (kt==Q36_KV_CACHE_Q8_0 || kt==Q36_KV_CACHE_Q4_0) &&
            q36_gpu_vy_muse_attn();
    bool aligned=vy || (!ring && kt==Q36_KV_CACHE_Q8_0 && vt==Q36_KV_CACHE_Q4_0 &&
                        q36_gpu_muse_aligned());
    unsigned cap=ring && ring<g->cap ? ring : g->cap;
    unsigned row=ring ? pos%ring : pos;
    if (ring && !q36_gpu_muse_op(g->q,g->key,g->rope,NULL,NULL,
                                 (uint32_t[8]){0},MUSE_H+MUSE_KH,n,1)) return false;
    for (unsigned off=0;off<n;) {
        unsigned count=n-off<cap-row ? n-off : cap-row;
        unsigned bytes=count*MUSE_K*4;
        q36_gpu_tensor *k=off ? q36_gpu_tensor_view(g->key,off*MUSE_K*4,bytes) : g->key;
        q36_gpu_tensor *v=off ? q36_gpu_tensor_view(g->value,off*MUSE_K*4,bytes) : g->value;
        bool ok=k && v && ((vy && q36_gpu_vy_muse_store(g->k[i],g->v[i],k,v,kt,row,count)) ||
                           q36_gpu_muse_kv_store(g->k[i],g->v[i],k,v,row,count,cap,MUSE_K,kt,vt,aligned));
        if (off) { q36_gpu_tensor_free(k); q36_gpu_tensor_free(v); }
        if (!ok) return false;
        off+=count;
        row=0;
    }
    if (vy) return q36_gpu_vy_muse_attention(g->up,g->partials,g->q,g->k[i],g->v[i],g->gate,kt,pos,n,ring);
    unsigned keys=ring && pos+n>MUSE_WINDOW ? MUSE_WINDOW : pos+n;
    unsigned limit=q36_gpu_tensor_bytes(g->partials)/(n*MUSE_H*(MUSE_HD+2)*4);
    unsigned span=((keys+limit-1)/limit+511u)&~511u;
    unsigned spans=(keys+span-1)/span;
    uint32_t params[]={1,pos,ring,kt,vt,spans,span,aligned};
    q36_gpu_tensor *out=spans>1 ? g->partials : g->up;
    if (!q36_gpu_muse_op(out,g->q,g->k[i],g->v[i],g->gate,params,MUSE_H,n,spans)) return false;
    params[0]=2;
    return spans==1 || q36_gpu_muse_op(g->up,g->partials,NULL,NULL,g->gate,params,MUSE_H,n,1);
}

static bool muse_gpu_residual(muse_gpu *g,const q36_model *m,const q36_tensor *w,unsigned n) {
    if (n==1 || (n<=4 && g->draft && g->draft->verify))
        return q36_gpu_add_rms_norm_q8_k_tensor(g->tmp,g->x,g->x,g->norm,m->map,m->size,
                                               w->abs_offset,MUSE_D,n,MUSE_EPS,g->packed);
    return q36_gpu_add_rms_norm_tensor(g->tmp,g->x,g->x,g->norm,m->map,m->size,
                                       w->abs_offset,MUSE_D,n,MUSE_EPS) &&
           q36_gpu_quantize_q8_k_tensor(g->packed,g->tmp,MUSE_D,n);
}

/* Most types multiply the packed activations; Q8_0 and Q2_0 take x itself. */
static bool muse_gpu_matmul(muse_gpu *g,const q36_model *m,const q36_tensor *w,
                            q36_gpu_tensor *x,q36_gpu_tensor *out,unsigned n) {
    if (q36_gpu_vy_dense(out,m->map,m->size,w->abs_offset,w->type,w->dim[0],w->dim[1],g->packed,n)) return true;
    if (w->type==Q36_TENSOR_Q2_0) return df_mm(m,w,out,x,n);
    if (w->type==Q36_TENSOR_Q8_0)
        return q36_gpu_tensor_matmul_scaled(m,w,x,out,w->dim[0],w->dim[1],n,1);
    return q36_gpu_tensor_matmul_q8_scaled(m,w,g->packed,out,w->dim[0],w->dim[1],n,1);
}

/* Both branches contribute their post-normalized output to the residual. */
static bool muse_gpu_branch(q36_session *s,unsigned i,unsigned n,bool ffn) {
    muse_gpu *g=s->runtime;
    float scale=ffn ? s->directional_steering_ffn_scale : s->directional_steering_attn_scale;
    if (scale && (s->engine->directional_steering_layers & (UINT64_C(1)<<i)) &&
        !q36_gpu_directional_steering_project_tensor(g->norm,s->engine->directional_steering_gpu,
                                                     i,MUSE_D,n,scale)) return false;
    return q36_dump_activation_gpu(s,ffn ? Q36_DUMP_FFN_OUT : Q36_DUMP_ATTN_OUT,i,g->norm);
}

static bool muse_gpu_forward_input(q36_session *s,const int *ids,const float *image,
                                   unsigned n,unsigned pos,bool logits) {
    q36_engine *e=s->engine;
    muse_gpu *g=s->runtime;
    const q36_model *m=&e->model;
    if (!n || n>g->batch || pos+n>g->cap) return false;
    /* OpenCode can replace the last user turn during compaction. Preserve
     * the entire rewind range available before the first decode write. */
    if (g->prompt && !g->saved_written && pos+n>g->ring) {
        if (muse_prompt_rings(g,false)) g->saved_written=g->written;
        else g->prompt=0;
    }
    /* A rejected draft or a shorter retry can leave the ring further
     * advanced than the committed token count. Only a fresh prompt resets it. */
    if (!pos || pos+n>g->written) g->written=pos+n;
    float *embedding=q36_gpu_tensor_contents(g->x), *rope=q36_gpu_tensor_contents(g->rope);
    if (!embedding || !rope) return false;
    for (unsigned j=0;j<n;j++) {
        if (image) memcpy(embedding+j*MUSE_D,image+j*MUSE_D,MUSE_D*sizeof(float));
        else if (!q36_embed_token(e,ids[j],embedding+j*MUSE_D)) return false;
        muse_rope(rope+j*MUSE_HD,pos+j);
    }
    s->logits_host_valid=s->gpu_top2_valid=false;
    if (!q36_gpu_rms_norm_plain_rows_tensor(g->x,g->x,MUSE_D,n,MUSE_EPS)) return false;
#define NORM(dst,x,w,d,rows,eps) q36_gpu_rms_norm_weight_rows_tensor(dst,x,m->map,m->size,(w)->abs_offset,d,rows,eps)
#define MM(w,x,dst,rows) muse_gpu_matmul(g,m,w,x,dst,rows)
    if (!NORM(g->norm,g->x,e->weights.layer[0].attn_norm,MUSE_D,n,MUSE_EPS) ||
        !q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,n)) return false;
    for (int i=0;i<MUSE_LAYERS;i++) {
        const q36_layer_weights *l=&e->weights.layer[i];
        /* Carry the FFN output into the next attention norm so decode
         * can add, normalize and pack the residual in two dispatches. */
        if (i && !muse_gpu_residual(g,m,l->attn_norm,n)) return false;
        if (s->dump_active &&
            ((i && !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_POST,i-1,g->x)) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_PRE,i,g->x) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_ATTN_NORM,i,i ? g->tmp : g->norm))) return false;
        if (g->draft && i%12==2 && !q36_gpu_dflash_op(g->draft->taps,g->x,NULL,NULL,
                (uint32_t[8]){0,0,0,i/12},MUSE_D/64,1,n)) return false;
        q36_gpu_tensor *in=i ? g->tmp : g->norm;
        if (!MM(l->attn_q,in,g->q,n) || !MM(l->attn_k,in,g->key,n) ||
            !MM(l->attn_v,in,g->value,n) || !MM(l->attn_gate,in,g->gate,n) ||
            !NORM(g->q,g->q,l->attn_q_norm,MUSE_HD,n*MUSE_H,MUSE_EPS) ||
            !NORM(g->key,g->key,l->attn_k_norm,MUSE_HD,n*MUSE_KH,MUSE_EPS) ||
            !muse_gpu_attention(g,e,i,pos,n) ||
            !q36_gpu_quantize_q8_k_tensor(g->packed,g->up,MUSE_Q,n) ||
            !MM(l->attn_output,g->up,g->tmp,n) ||
            !NORM(g->norm,g->tmp,l->post_attention_norm,MUSE_D,n,MUSE_POST_EPS) ||
            !muse_gpu_branch(s,i,n,false) ||
            !muse_gpu_residual(g,m,l->ffn_norm,n) ||
            !q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_ATTN,i,g->x) ||
            !q36_dump_activation_gpu(s,Q36_DUMP_FFN_NORM,i,g->tmp) ||
            !MM(l->ffn_gate_shexp,g->tmp,g->gate,n) || !MM(l->ffn_up_shexp,g->tmp,g->up,n)) return false;
        if (!q36_gpu_swiglu_q8_k_tensor(g->mid,g->packed,g->gate,g->up,MUSE_F,n,0,1) &&
            (!q36_gpu_swiglu_tensor(g->mid,g->gate,g->up,n*MUSE_F,0,1) ||
             !q36_gpu_quantize_q8_k_tensor(g->packed,g->mid,MUSE_F,n))) return false;
        if (!MM(l->ffn_down_shexp,g->mid,g->tmp,n) ||
            !NORM(g->norm,g->tmp,l->post_ffn_norm,MUSE_D,n,MUSE_POST_EPS) ||
            !muse_gpu_branch(s,i,n,true)) return false;
    }
    if (!q36_gpu_add_tensor(g->x,g->x,g->norm,MUSE_D*n)) return false;
    if (s->dump_active) {
        unsigned last=MUSE_LAYERS-1;
        if (!q36_dump_activation_gpu(s,Q36_DUMP_RESIDUAL_POST,last,g->x)) return false;
        if (q36_dump_wants(s,Q36_DUMP_OUTPUT_NORM,last) &&
            (!NORM(g->norm,g->x,e->weights.output_norm,MUSE_D,n,MUSE_EPS) ||
             !q36_dump_activation_gpu(s,Q36_DUMP_OUTPUT_NORM,last,g->norm))) return false;
        if (!q36_dump_activations_gpu(s)) return false;
    }
    if (g->draft && !g->draft->verify) {
        g->draft->depth=g->draft->full_blocks=0;
        if (!df_inject(s,pos,n)) return false;
    }
    if (!logits) return true;
    if (g->draft && g->draft->verify) {
        uint32_t p[8]={3,0,0,0,0,0,0,n*MUSE_VOCAB};
        return NORM(g->norm,g->x,e->weights.output_norm,MUSE_D,n,MUSE_EPS) &&
               q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,n) &&
               MM(e->weights.output,g->norm,g->logits,n) &&
               q36_gpu_muse_op(g->logits,NULL,NULL,NULL,NULL,p,(n*MUSE_VOCAB+127)/128,1,1);
    }
    q36_gpu_tensor *last=q36_gpu_tensor_view(g->x,(n-1)*MUSE_D*4,MUSE_D*4);
    bool ok=last && NORM(g->norm,last,e->weights.output_norm,MUSE_D,1,MUSE_EPS);
    q36_gpu_tensor_free(last);
    uint32_t p[8]={3,0,0,0,0,0,0,MUSE_VOCAB};
    if (!ok || !q36_gpu_quantize_q8_k_tensor(g->packed,g->norm,MUSE_D,1) ||
        !MM(e->weights.output,g->norm,g->logits,1) ||
        !q36_gpu_muse_op(g->logits,NULL,NULL,NULL,NULL,p,(MUSE_VOCAB+127)/128,1,1) ||
        !q36_gpu_tensor_read(g->logits,0,s->logits,MUSE_VOCAB*4)) return false;
#undef NORM
#undef MM
    s->logits_host_valid=true;
    return true;
}

static bool muse_gpu_forward(q36_session *s,const int *ids,unsigned n,unsigned pos,bool logits) {
    /* VEYRA_MUSE_SUBMIT=N: dispatches of a plain step in a submission, 32 without it. Checked steps have 128. */
    const char *setting=n==1 ? getenv("VEYRA_MUSE_SUBMIT") : NULL;
    uint32_t previous=setting ? q36_gpu_submit_limit((uint32_t)atoi(setting)) : 0;
    bool ok=muse_gpu_forward_input(s,ids,NULL,n,pos,logits);
    if (setting) q36_gpu_submit_limit(previous);
    return ok;
}
#endif
