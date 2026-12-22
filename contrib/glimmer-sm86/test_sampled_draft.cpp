// CPU only. Compares accept_sampled() plus a port of the device commit kernel with
// one-token-at-a-time Options::sample(), the unmodified serial sampler.
#include "runner/request.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using glimmer::Options;
using std::vector;
constexpr int M=16;
void need(bool ok,const char* what){if(!ok){std::printf("FAIL %s\n",what);std::exit(1);}}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ull;x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);}
// Scores depend on the last three tokens and the position. A coarse grid gives many exact ties.
struct Model {
    int V;uint64_t seed;bool stops;
    vector<float> operator()(const vector<int>& c)const{
        uint64_t h=mix(seed+c.size());
        for(size_t i=c.size()>3?c.size()-3:0;i<c.size();i++)h=mix(h^c[i]);
        vector<float> x(V);
        for(int i=0;i<V;i++)x[i]=std::round(float(mix(h+i)%1000)/1000*6*8)/8;
        for(int i=0;i<6;i++)x[mix(h^(77+i))%V]=16-1.5f*i;
        if(stops&&h%40==0)x[h&64?200001:200008]=17;
        return x;
    }
};
int argmax(const vector<float>& x){int b=0;for(int i=1;i<int(x.size());i++)if(x[i]>x[b])b=i;return b;}
bool stop(int t){return t==200001||t==200008;}
// Port of accept() in glimmer/draft/spec_commit.cu, statement by statement.
struct State {int anchor,pos,committed_count,remaining,stopped,commit_k;};
struct Out {int count,emitted_ids[M],stop_flag,pos;};
void accept(State* s,const int* ids,const int* target,Out* out){
    Out r{};
    for(int i=0;i<M && !s->stopped && s->remaining>0;i++){
        int next=target[i];
        r.emitted_ids[r.count++]=next;
        s->anchor=next;
        --s->remaining;
        if(next==200001 || next==200008 || !s->remaining){s->stopped=1;break;}
        if(i==M-1 || next!=ids[i+1])break;
    }
    s->committed_count=r.count;
    s->commit_k=r.count-1;
    s->pos+=r.count;
    r.pos=s->pos;
    r.stop_flag=s->stopped|=(s->remaining<=0);
    *out=r;
}
vector<int> serial(const Model& m,Options o,int tokens){
    vector<int> c{1,2,3},ids;
    do{int t=o.sample(m(c));c.push_back(t);ids.push_back(t);}while(int(ids.size())<tokens&&!stop(ids.back()));
    return ids;
}
// kind 0 greedy chain, 1 random, 2 the future serial tokens with an error now and then,
// 3 always wrong, 4 all right. bug 1 keeps drawing after a mismatch, 2 commits the greedy token.
vector<int> drafted(const Model& m,Options o,int tokens,int kind,const vector<int>& truth,uint64_t noise,int bug,int& rounds){
    vector<int> c{1,2,3},ids;
    int first=o.sample(m(c));
    ids.push_back(first);
    State s{first,3,0,tokens-1,0,0};
    rounds=0;
    while(int(ids.size())<tokens&&!stop(ids.back())){
        int draft[M]={s.anchor},target[M];
        auto guess=c;guess.push_back(s.anchor);
        for(int i=1;i<M;i++){
            size_t at=ids.size()+i-1;
            int real=at<truth.size()?truth[at]:0,t;
            noise=mix(noise);
            if(kind==0)t=argmax(m(guess));
            else if(kind==1)t=noise%m.V;
            else if(kind==2)t=noise%6?real:int(noise%m.V);
            else if(kind==3)t=(real+1)%m.V;
            else t=real;
            draft[i]=t;guess.push_back(t);
        }
        std::fill_n(target,int(M),-1);
        vector<float> x;
        // Row i sees the committed text, the anchor and i guesses, right or wrong.
        auto row=[&](int i){auto k=c;k.insert(k.end(),draft,draft+i+1);x=m(k);return x.data();};
        int count=glimmer::accept_sampled(o,draft,M,tokens-int(ids.size()),m.V,row,target);
        if(bug==1&&count<M)o.rng();
        if(bug==2){row(count-1);target[count-1]=argmax(x);}
        Out out;accept(&s,draft,target,&out);
        need(out.count==count||bug,"host and commit kernel disagree on the count");
        need(std::equal(target,target+out.count,out.emitted_ids),"emitted IDs");
        c.insert(c.end(),draft,draft+out.count); // inputs whose K/V rows become permanent
        ids.insert(ids.end(),out.emitted_ids,out.emitted_ids+out.count);
        for(size_t i=3;i<c.size()&&!bug;i++)need(c[i]==ids[i-3],"committed K/V rows differ from the output");
        need(s.pos==int(c.size())&&s.anchor==ids.back(),"state");
        rounds++;
    }
    return ids;
}
struct Set {double t,p,min_p;int k;const char* name;};
const Set sets[]={{.6,.95,0,20,"t0.6 k20 p.95"},{1,.95,0,64,"t1.0 k64 p.95"},{1,.95,0,0,"t1.0 k0 p.95"},{1,1,0,0,"t1.0 k0 p1"},
                  {.8,1,0,40,"t0.8 k40 p1"},{1.3,.9,.05,100,"t1.3 k100 p.9 m.05"},{2,1,.02,0,"t2.0 k0 p1 m.02"},{.01,.5,0,1,"t.01 k1 p.5"},{.7,.8,.01,0,"t0.7 k0 p.8 m.01"}};
Options make(const Set& s,uint64_t seed){Options o;o.temperature=s.t;o.top_p=s.p;o.min_p=s.min_p;o.top_k=s.k;o.rng.seed(seed);return o;}
int main(){
    const char* kinds[]={"greedy","random","mostly right","always wrong","all right"};
    long runs=0,tokens=0;int caught[3]={};
    for(auto& set:sets)for(int kind=0;kind<5;kind++){
        long n=0,r=0;
        for(uint64_t seed=0;seed<60;seed++){
            Model m{512,mix(seed),false};
            int limit=1+int(mix(seed*7+kind)%90),rounds;
            auto o=make(set,seed);
            auto a=serial(m,o,limit),b=drafted(m,o,limit,kind,a,seed,0,rounds);
            need(a==b,"drafted text differs from serial");
            n+=a.size()-1;r+=rounds;runs++;tokens+=a.size();
            for(int bug=1;bug<3;bug++)caught[bug]+=drafted(m,o,limit,kind,a,seed,bug,rounds)!=a;
        }
        if(kind==0||kind==3||kind==4)std::printf("%-20s %-12s tokens/round %.2f\n",set.name,kinds[kind],double(n)/r);
    }
    std::printf("small vocabulary: %ld runs, %ld tokens identical to serial\n",runs,tokens);
    std::printf("negative controls: extra draw changed %d runs, greedy commit changed %d runs\n",caught[1],caught[2]);
    need(caught[1]>0&&caught[2]>0,"negative controls were not detected");
    int stopped=0;runs=0;
    for(int i=0;i<2;i++)for(int kind:{0,2,4})for(uint64_t seed=0;seed<4;seed++){
        Model m{202048,mix(seed+900),true};int rounds;
        auto o=make(sets[i],seed);
        auto a=serial(m,o,60),b=drafted(m,o,60,kind,a,seed,0,rounds);
        need(a==b,"full vocabulary, drafted text differs");
        stopped+=stop(a.back());runs++;
    }
    std::printf("full vocabulary: %ld runs identical, %d ended at a stop token\n",runs,stopped);
    need(stopped>0,"no stop token was exercised");
    // sample_row() against sample(): same token and same generator state on every row.
    long rows=0;
    for(auto& set:sets)for(int i=0;i<40;i++){
        Model m{i%4?202048:777+i,mix(i*31+5),false};
        auto x=m({i,2,3});
        if(i%5==0)std::fill(x.begin(),x.end(),1.f);              // every score ties
        if(i%5==1)for(size_t j=0;j<x.size();j++)x[j]=float(j)/16; // ascending, every entry replaces one
        if(i%5==2)for(auto& v:x)v=v<1?-0.f:v<2?0.f:v-8;          // both zeros and negative scores
        if(i%5==3)for(size_t j=0;j<x.size();j++)x[j]=20*std::tanh((float(mix(i+j)%4000)/50-40)/20); // softcap range
        auto a=make(set,i),b=a;
        for(int j=0;j<3;j++)need(a.sample(x)==b.sample_row(x.data(),x.size()),"sample_row differs");
        need(a.rng==b.rng,"generator state");rows+=3;
    }
    std::printf("sample_row equals sample on %ld draws\n",rows);
    using C=std::chrono::steady_clock;
    Model m{202048,3,false};auto x=m({1,2,3});
    for(int i=0;i<4;i++){
        auto o=make(sets[i],1);int sum=0;
        auto t0=C::now();for(int j=0;j<20;j++)sum+=o.sample(x);
        auto t1=C::now();for(int j=0;j<20;j++)sum+=o.sample_row(x.data(),x.size());
        auto t2=C::now();
        auto ms=[](auto d){return std::chrono::duration<double,std::milli>(d).count()/20;};
        std::printf("%-20s sample %.3f ms, sample_row %.3f ms per token (%d)\n",sets[i].name,ms(t1-t0),ms(t2-t1),sum&1);
    }
    std::puts("PASS");
}
