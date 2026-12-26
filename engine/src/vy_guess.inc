/* VEYRA_GUESS=1, a trial that changes no result: could a later layer's experts be asked for ahead?
 *
 * At every layer the routers of the next six are applied to what is known there, in two ways: to the router input of this layer,
 * and to its residual, mixed as the later layer will mix its own. The pager notes what each layer really asked for, what of it was
 * missing, and when. After the step both are compared, the two ways also with the mean error of the steps before taken off, one
 * number for each expert. Distance 0 is the layer itself and has to be right in every case.
 * VEYRA_GUESS=2 only notes the times, which the products of the trial would make longer.
 * For steps of up to 8 tokens. Included by q36_qwen4_gpu.inc. SPDX-License-Identifier: GPL-3.0-or-later */
#include "vy_experts.h"

enum { VY_GUESS_FAR=7, VY_GUESS_WAYS=4, VY_GUESS_BEST=16, VY_GUESS_ROWS=8, VY_GUESS_ROW=65536, VY_GUESS_LAYERS=48 };
static struct vy_guess {
    const struct vy_need *need; /* of each layer, from the pager */
    q36_gpu_tensor *out[VY_GUESS_LAYERS/4], *side; /* scores: 4 layers x 2 ways x 8 distances in a row of 65536 bytes */
    float *scores[VY_GUESS_LAYERS/4]; /* read from there */
    uint32_t rows; /* of the step that is not judged yet, 0: none */
    bool failed, times; /* times: VEYRA_GUESS=2 */
    float off[VY_GUESS_LAYERS][VY_GUESS_FAR][2][VY_EXPERTS]; /* mean error of the scores */
    uint32_t seen[VY_GUESS_LAYERS][VY_GUESS_FAR];
    struct vy_guess_sums {
        struct {
            uint64_t same, of; /* of the 8 experts of a row among the 8 best guesses */
            uint64_t missing, right[VY_GUESS_BEST], wrong[VY_GUESS_BEST]; /* guesses that were not in memory, by their rank */
            uint64_t waits, cleared[VY_GUESS_BEST]; /* layers that missed any, and by which rank all of those were guessed */
        } of[VY_GUESS_FAR][VY_GUESS_WAYS];
        double lead[VY_GUESS_FAR], waited[VY_GUESS_FAR]; /* from the question of the guessing layer to that of the later one */
        uint64_t leads[VY_GUESS_FAR], steps, tokens, lost, missing;
    } sum;
} *vy_guess;

static uint64_t vy_guess_at(uint32_t il, uint32_t way, uint32_t far) { return ((uint64_t)(il%4)*16+way*8+far)*VY_EXPERTS*sizeof(float); }

static const float *vy_guess_scores(uint32_t il, uint32_t way, uint32_t far, uint32_t row) {
    return vy_guess->scores[il/4]+(row*(uint64_t)VY_GUESS_ROW+vy_guess_at(il,way,far))/sizeof(float);
}

/* The best first, of equal ones the first. */
static void vy_guess_best(const float *score, const float *off, uint16_t best[VY_GUESS_BEST]) {
    float value[VY_GUESS_BEST];
    int n=0;
    for (int e=0; e<VY_EXPERTS; e++) {
        const float v=score[e]+(off ? off[e] : 0);
        if (n==VY_GUESS_BEST && !(v>value[n-1])) continue;
        int i=n<VY_GUESS_BEST ? n++ : n-1;
        for (; i && v>value[i-1]; i--) value[i]=value[i-1], best[i]=best[i-1];
        value[i]=v, best[i]=(uint16_t)e;
    }
}

/* Compares the scores of the last step with what the pager saw. */
static void vy_guess_judge(uint32_t layers, uint32_t rows) {
    const struct vy_need *need=vy_guess->need;
    struct vy_guess_sums *sum=&vy_guess->sum;
    for (uint32_t il=0; il<layers; il++)
        if (need[il].count!=8*rows || need[il].answered<need[il].asked || (il && need[il].asked<need[il-1].answered)) { sum->lost++; return; }
    sum->steps++, sum->tokens+=rows;
    for (uint32_t il=0; il<layers; il++) {
        const struct vy_need *w=need+il;
        bool used[VY_EXPERTS]={0};
        uint32_t missing=0;
        for (uint32_t i=0; i<w->count; i++) if (!used[w->ids[i]]) used[w->ids[i]]=true, missing+=!w->here[w->ids[i]];
        sum->missing+=missing;
        for (uint32_t far=1; far<VY_GUESS_FAR && far<=il; far++) {
            sum->lead[far]+=w->asked-need[il-far].asked, sum->leads[far]++;
            for (uint32_t k=il-far; k<il; k++) sum->waited[far]+=need[k].answered-need[k].asked;
        }
        for (uint32_t far=0; !vy_guess->times && far<VY_GUESS_FAR && far<=il; far++) {
            const uint32_t from=il-far;
            for (uint32_t way=0; way<VY_GUESS_WAYS; way++) {
                uint16_t best[VY_GUESS_ROWS][VY_GUESS_BEST];
                bool said[VY_EXPERTS]={0};
                uint32_t left=missing;
                for (uint32_t t=0; t<rows; t++) {
                    vy_guess_best(vy_guess_scores(from,way%2,far,t),way>1 ? vy_guess->off[il][far][way%2] : NULL,best[t]);
                    for (int i=0; i<8; i++) for (int j=0; j<8; j++) sum->of[far][way].same+=best[t][i]==w->ids[8*t+j];
                }
                sum->of[far][way].of+=8*rows, sum->of[far][way].missing+=missing, sum->of[far][way].waits+=missing>0;
                for (int i=0; i<VY_GUESS_BEST; i++) for (uint32_t t=0; t<rows; t++) {
                    const uint16_t e=best[t][i];
                    if (said[e]) continue;
                    said[e]=true;
                    if (w->here[e]) continue;
                    if (!used[e]) { sum->of[far][way].wrong[i]++; continue; }
                    sum->of[far][way].right[i]++;
                    if (!--left) sum->of[far][way].cleared[i]++;
                }
            }
            /* What to take off the next time: the mean, and after 200 rows one that forgets. */
            for (uint32_t t=0; far && t<rows; t++) {
                const uint32_t seen=vy_guess->seen[il][far]++;
                const float *real=vy_guess_scores(il,0,0,t), share=1.f/(seen<200 ? seen+1 : 200);
                for (uint32_t way=0; way<2; way++) {
                    const float *s=vy_guess_scores(from,way,far,t);
                    float *off=vy_guess->off[il][far][way];
                    for (int e=0; e<VY_EXPERTS; e++) off[e]+=share*(real[e]-s[e]-off[e]);
                }
            }
        }
    }
}

static bool vy_guess_look(void) {
    const uint32_t rows=vy_guess->rows;
    if (!rows) return true;
    vy_guess->rows=0;
    for (uint32_t i=0; !vy_guess->times && i<(Q36_N_LAYER+3)/4; i++)
        if (!q36_gpu_tensor_read(vy_guess->out[i],0,vy_guess->scores[i],(uint64_t)rows*VY_GUESS_ROW)) return false;
    vy_guess_judge(Q36_N_LAYER,rows);
    return true;
}

/* What was found since the last call, printed or not. */
void vy_guess_report(bool print) {
    static const char *const name[VY_GUESS_WAYS]={"input","own mix","input, corrected","own mix, corrected"};
    if (!vy_guess || !vy_guess->need || !vy_guess_look()) return;
    const struct vy_guess_sums *sum=&vy_guess->sum;
    const double steps=sum->steps ? (double)sum->steps : 1;
    if (print) printf("{\"guess_steps\":%llu,\"rows\":%.2f,\"lost\":%llu,\"failed\":%d,\"missing_per_step\":%.2f}\n",(unsigned long long)sum->steps,
        sum->tokens/steps,(unsigned long long)sum->lost,vy_guess->failed,sum->missing/steps);
    for (int far=1; print && far<VY_GUESS_FAR; far++) if (sum->leads[far])
        printf("{\"ahead\":%d,\"lead_ms\":%.3f,\"lead_ms_without_waits\":%.3f}\n",far,1e3*sum->lead[far]/sum->leads[far],
            1e3*(sum->lead[far]-sum->waited[far])/sum->leads[far]);
    /* For the best 2, 4 .. guesses of a row: the share of the missing experts among them, of the waits with all of theirs
     * among them, and how many missing ones a step would read for nothing. */
    for (int far=0; print && !vy_guess->times && far<VY_GUESS_FAR; far++) for (int way=0; way<(far ? VY_GUESS_WAYS : 2); way++) {
        uint64_t found=0, useless=0, cleared=0;
        const double missing=sum->of[far][way].missing ? (double)sum->of[far][way].missing : 1, waits=sum->of[far][way].waits ? (double)sum->of[far][way].waits : 1;
        printf("{\"guess\":\"%s\",\"ahead\":%d,\"same_of_8\":%.4f,\"missing_per_step\":%.2f,\"waits_per_step\":%.2f,\"best\":{",name[way],far,
            sum->of[far][way].of ? (double)sum->of[far][way].same/sum->of[far][way].of : 0.0,sum->of[far][way].missing/steps,sum->of[far][way].waits/steps);
        for (int i=0; i<VY_GUESS_BEST; i++) {
            found+=sum->of[far][way].right[i], useless+=sum->of[far][way].wrong[i], cleared+=sum->of[far][way].cleared[i];
            if (i==1 || i==3 || i==5 || i==7 || i==9 || i==11 || i==15)
                printf("%s\"%d\":[%.4f,%.4f,%.2f]",i>1 ? "," : "",i+1,found/missing,cleared/waits,useless/steps);
        }
        printf("}}\n");
    }
    memset(&vy_guess->sum,0,sizeof(vy_guess->sum));
}

static void vy_guess_free(void) {
    if (!vy_guess) return;
    for (int i=0; i<VY_GUESS_LAYERS/4; i++) q36_gpu_tensor_free(vy_guess->out[i]), free(vy_guess->scores[i]);
    q36_gpu_tensor_free(vy_guess->side);
    free(vy_guess);
    vy_guess=NULL;
}

static bool vy_guess_start(q36_q4_gpu *g, bool times) {
    if (!(vy_guess=calloc(1,sizeof(*vy_guess)))) return false;
    vy_guess->times=times;
    bool ok=times || (vy_guess->side=q36_gpu_tensor_alloc_uninitialized(VY_GUESS_ROWS*VY_GUESS_ROW));
    for (uint32_t i=0; ok && !times && i<(Q36_N_LAYER+3)/4; i++)
        ok=(vy_guess->out[i]=q36_gpu_tensor_alloc(VY_GUESS_ROWS*VY_GUESS_ROW)) && (vy_guess->scores[i]=malloc(VY_GUESS_ROWS*VY_GUESS_ROW));
    return ok && (vy_guess->need=vy_experts_watch(g->experts));
}

/* Before the feed-forward half of layer il: its router input is in X, the residual with the attention in R. */
static bool vy_guess_layer(q36_session *s, q36_q4_gpu *g, const q36_model *m, uint32_t il) {
    const uint32_t n=g->batch ? g->tokens : 1;
    const char *setting=getenv("VEYRA_GUESS");
    const int on=setting ? atoi(setting) : 0;
    if (on<1 || !g->experts || !g->qwen4 || Q36_N_EMBD!=2048 || Q36_N_EXPERT!=VY_EXPERTS || Q36_N_EXPERT_USED!=8 ||
        Q36_N_LAYER>VY_GUESS_LAYERS || il>=Q36_N_LAYER || n>VY_GUESS_ROWS || (vy_guess && vy_guess->failed)) return true;
    if (!vy_guess && !vy_guess_start(g,on==2)) {
        fprintf(stderr,"veyra: no memory for VEYRA_GUESS\n");
        if (vy_guess) vy_guess->failed=true;
        return true;
    }
    if (!il) {
        if (!vy_guess_look()) return false;
        vy_guess->rows=n;
    } else if (vy_guess->rows!=n) return true;
    if (vy_guess->times) return true;
    q36_gpu_tensor **v=g->batch ? g->base : g->v;
    /* A row of side: the mix, the injection, the normalized streams, the low state, its packed input. */
    static const uint32_t place[5]={49152,57344,0,32768,36864};
    q36_gpu_tensor *part[5]={0};
    bool ok=true;
    for (int i=0; i<5; i++) ok=(part[i]=q36_gpu_tensor_view(vy_guess->side,place[i],VY_GUESS_ROWS*VY_GUESS_ROW-place[i])) && ok;
    for (uint32_t far=0; ok && far<VY_GUESS_FAR && il+far<Q36_N_LAYER; far++) {
        const q36_layer_weights *l=s->engine->weights.layer+il+far;
        const q36_tensor *down=l->hc_ffn_down->parent;
        const struct vy_hc h={part[0],part[1],part[2],part[3],part[4],v[Q4_R],l->hc_ffn_norm->abs_offset,down ? down->abs_offset : 0,l->hc_ffn_up->abs_offset};
        if (!down || down->type!=Q36_TENSOR_Q8_0 || l->hc_ffn_up->type!=Q36_TENSOR_Q8_0 || !q36_gpu_vy_hc(&h,m->map,m->size,n)) {
            fprintf(stderr,"veyra: VEYRA_GUESS cannot mix for layer %u, it needs VEYRA_HC=2\n",il+far);
            vy_guess->failed=true, vy_guess->rows=0;
            break;
        }
        for (uint32_t way=0; ok && way<2; way++) {
            const uint64_t at=vy_guess_at(il,way,far);
            q36_gpu_tensor *out=q36_gpu_tensor_view(vy_guess->out[il/4],at,(uint64_t)(n-1)*VY_GUESS_ROW+VY_EXPERTS*sizeof(float));
            ok=out && q36_q4_gpu_mm_to(g,m,l->ffn_gate_inp,out,way ? part[0] : v[Q4_X]);
            q36_gpu_tensor_free(out);
        }
    }
    for (int i=0; i<5; i++) q36_gpu_tensor_free(part[i]);
    return ok;
}
