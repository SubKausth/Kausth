#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using namespace juce;
static Colour accent(0xff8b3dff);
struct P { const char* id; const char* name; float lo, hi, def; const char* ch=nullptr; };
#define WTM "Wavetable|Sample|Granular"
#define SRC "-|LFO 1|Envelope|Velocity|LFO 2"
#define DST "-|Cutoff|WT A|WT B|Pitch|Volume A|Volume B|Warp"
#define SLOT(n) {"src" n,"Fonte",0,4,0,SRC},{"dst" n,"Destino",0,7,0,DST},{"amt" n,"Quantidade",-1,1,0}
static const P ps[] = {
 {"pos1","WT Pos",0,1,.33f},{"lvl1","Volume",0,1,.8f},{"oct1","Oitava",-2,2,0},{"pos2","WT Pos",0,1,.66f},{"lvl2","Volume",0,1,0},{"semi2","Semi",-24,24,0},{"det","Detune",0,1,.2f},{"sub","Sub",0,1,0},{"noise","Ruido",0,1,0},
 {"rate","Rate",0,5,3},{"lfocut","Wobble",0,1,0},{"lfopos","LFO WT",0,1,0},
 {"cut","Cutoff",30,18000,18000},{"res","Reso",.5f,10,.7f},{"envcut","Env Filtro",0,1,0},{"a","Attack",.001f,4,.005f},{"d","Decay",.01f,4,.3f},{"s","Sustain",0,1,1},{"r","Release",.01f,5,.1f},
 {"drive","Distorcao",0,1,0},{"crush","Downsample",0,1,0},{"verb","Reverb",0,1,0},{"gain","Master",0,1,.6f},
 {"mode1","Modo",0,2,0,WTM},{"mode2","Modo",0,2,0,WTM},{"semi1","Semi",-24,24,0},{"fine1","Fine",-100,100,0},{"fine2","Fine",-100,100,0},{"uni1","Unison",1,3,1},{"uni2","Unison",1,3,1},{"det2","Detune",0,1,.2f},{"oct2","Oitava",-2,2,0},
 SLOT("1"),SLOT("2"),SLOT("3"),SLOT("4"),
 {"tbl1","",0,70,0,"@"},{"tbl2","",0,70,0,"@"},{"wm1","Warp",0,4,0,"Off|Sync|Bend|FM|Fold"},{"wm2","Warp",0,4,0,"Off|Sync|Bend|FM|Fold"},{"wa1","Warp",0,1,0},{"wa2","Warp",0,1,0},{"kmode","",0,1,0,"Off|On"},{"ott","OTT",0,1,.6f},
 {"onA","",0,1,1,"Off|On"},{"onB","",0,1,1,"Off|On"},{"lcA","",0,1,0,"Off|On"},{"lcB","",0,1,0,"Off|On"},{"rate2","Rate",0,5,3,"1/1|1/2|1/4|1/8|1/8T|1/16"},
 {"cmix","Color",0,1,0},{"key","Tom",0,11,0,"C|C#|D|D#|E|F|F#|G|G#|A|A#|B"},{"chord","Acorde",0,3,0,"Menor|Maior|Sus|Quinta"},{"conv","Mix",0,1,0},{"ir","Ambiente",0,3,0,"Sala|Metal|Caverna|Arquivo"},{"stut","Stutter",0,3,0,"Off|1/8|1/16|1/32"}};
static const char* cats[]={"Classicos","Monster Growl","Vowel Growl","Wobble Sync","Gun Shot","Metal FM","Digital"};
static StringArray choices(const char* c){ if(String(c)!="@") return StringArray::fromTokens(c,"|","");
  StringArray a{"Basico"}; for(auto* n:cats) for(int v=1;v<=10;++v) a.add(String(n)+" "+String(v)); return a; }
constexpr int NT = 71, NP = 63, N = 2048, MIPS = 10, FR = 4;

struct Voice { int note=-1; float vel=0, hz=0, gp=0, ph[7]={}, ic1=0, ic2=0, hl[2][2]={}; double sp[2]={}; ADSR env; uint32 age=0; };

struct Kausth : AudioProcessor, Timer {
  std::atomic<float> shape[2][16]; double lfo2=0; float cb[6][4096]={}, cz[6]={}; int ci=0, sp=0, loadedIr=-1; std::vector<float> sbuf;
  dsp::Convolution conv; AudioBuffer<float> wet;
  void resetShapes(){ for(int i=0;i<16;++i){ shape[0][i]=.5f-.5f*std::cos(MathConstants<float>::twoPi*i/16); shape[1][i]=1-std::abs(i-8)/8.f; } saveShapes(); }
  void saveShapes(){ for(int n=0;n<2;++n){ String t; for(auto& v_:shape[n]) t<<v_.load()<<" "; state.state.setProperty("lfo"+String(n),t,nullptr); } }
  float shapeAt(int n,double ph){ float p=(float)ph*16; int i=(int)p&15; float m=p-std::floor(p); return shape[n][i]*(1-m)+shape[n][(i+1)&15]*m; }
  void loadIR(){ int t=(int)*v[61]; loadedIr=t; using C=dsp::Convolution;
    if(t==3){ File f(state.state.getProperty("irfile").toString()); if(f.existsAsFile()) conv.loadImpulseResponse(f,C::Stereo::yes,C::Trim::yes,0,C::Normalise::yes); return; }
    int len=(int)(sr*(t==0?.6:t==1?1.0:2.8)); AudioBuffer<float> b(2,len); Random r(7+t);
    for(int ch=0;ch<2;++ch){ float z=0; for(int i=0;i<len;++i){ float e=std::exp(-6.f*i/len), x=r.nextFloat()*2-1;
      if(t==1) x=x*.2f+std::sin(i*(.11f+ch*.003f))+std::sin(i*.29f)+std::sin(i*.47f); else if(t==2) x=z+=(x-z)*.15f;
      b.setSample(ch,i,x*e); } }
    conv.loadImpulseResponse(std::move(b),sr,C::Stereo::yes,C::Trim::no,C::Normalise::yes); }
  void timerCallback() override { if((int)*v[61]!=loadedIr) loadIR(); }
  ~Kausth() override { stopTimer(); }
  float color(float in,int key,int chord,float mix){ static const int iv[4][3]={{0,3,7},{0,4,7},{0,5,7},{0,7,12}}; float sum=0;
    for(int n=0;n<6;++n){ float hz=(float)MidiMessage::getMidiNoteInHertz(48+key+iv[chord][n%3]+12*(n/3)); float d=jmin(4090.f,(float)sr/hz);
      float rp=ci-d+4096; int a=(int)rp; float m=rp-a, y=cb[n][a&4095]*(1-m)+cb[n][(a+1)&4095]*m;
      cz[n]+=(y-cz[n])*.8f; y=in*.05f+.96f*cz[n]; cb[n][ci]=y; sum+=y; }
    ci=(ci+1)&4095; return in*(1-mix)+sum*.8f*mix; }
  float hp(Voice& x,int o,float cutOn,float in){ if(cutOn<.5f) return in; float k_=1-std::exp(-1400.f/(float)sr);
    for(auto& z:x.hl[o]){ z+=(in-z)*k_; in-=z; } return in; }
  AudioProcessorValueTreeState state; std::atomic<float>* v[NP];
  std::vector<float> wt; Voice voices[8]; uint32 counter=0; double sr=44100, lfo=0;
  Reverb reverb; MidiKeyboardState keys; float held=0; int holdN=0;
  int tb[2]={}, wm[2]={}; float wa[2]={}, lv[3]={}; dsp::LinkwitzRileyFilter<float> xf[4]; AudioBuffer<float> smp[2]; double smpSR[2]={44100,44100}; std::atomic<float> scope[N]; std::atomic<int> wp{0};

  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& p : ps) {
      String id(p.id);
      if (id=="rate") l.add(std::make_unique<AudioParameterChoice>(ParameterID{p.id,1}, p.name, StringArray{"1/1","1/2","1/4","1/8","1/8T","1/16"}, 3));
      else if (p.ch) l.add(std::make_unique<AudioParameterChoice>(ParameterID{p.id,1}, p.name, choices(p.ch), (int)p.def));
      else { NormalisableRange<float> r(p.lo,p.hi, (id.startsWith("oct")||id.startsWith("semi")||id.startsWith("uni"))?1.f:0.f);
        if (id=="cut") r.setSkewForCentre(800);
        l.add(std::make_unique<AudioParameterFloat>(ParameterID{p.id,1}, p.name, r, p.def)); }
    }
    return l;
  }
  Kausth() : AudioProcessor(BusesProperties().withOutput("Out",AudioChannelSet::stereo(),true)), state(*this,nullptr,"KAUSTH",layout()) {
    for (int i=0;i<NP;++i) v[i]=state.getRawParameterValue(ps[i].id);
    for (auto& s : scope) s=0;
    // wavetables com banda limitada: seno, serra, quadrada, growl
    wt.assign(NT*FR*MIPS*N,0.f);
    std::vector<float> sine(N); for(int i=0;i<N;++i) sine[i]=std::sin(MathConstants<float>::twoPi*i/N);
    for (int f=0;f<FR;++f) for (int m=0;m<MIPS;++m) {
      float* t=&wt[(f*MIPS+m)*N]; int maxH=jmax(1,512>>m);
      for (int h=1;h<=(f==0?1:maxH);++h) {
        float a = f<=1 ? 1.f/h : f==2 ? (h%2?1.f/h:0.f) : (std::exp(-square((h-9)/4.f))+.7f*std::exp(-square((h-23)/5.f))+1.f/(h*h))*.5f;
        for (int i=0;i<N;++i) t[i]+=a*sine[(i*h)%N];
      }
      float pk=0; for(int i=0;i<N;++i) pk=jmax(pk,std::abs(t[i]));
      for(int i=0;i<N;++i) t[i]/=pk;
    }
    build();
    resetShapes(); startTimer(120);
  }
  void build() {
    dsp::FFT ff(11); std::vector<float> x(N*2), y(N*2);
    for(int n=1;n<NT;++n) for(int f=0;f<FR;++f) {
      int c=(n-1)/10, v=(n-1)%10; float g=f/(float)(FR-1); Random r(n*31+f); std::fill(x.begin(),x.end(),0.f);
      for(int i=0;i<N;++i){ float t=i/(float)N, w=MathConstants<float>::twoPi*t, o=0; auto S=[&](float h){return std::sin(w*h);};
        if(c==0){ float saw=2*t-1, tri=1-4*std::abs(t-.5f), sq=t<.5f?1.f:-1.f;
          const float a[]={S(1),tri,saw,sq,t<.25f-.2f*g?1.f:-1.f,std::abs(S(.5f)),saw+.5f*(2*std::fmod(t*2,1.f)-1),S(1)+S(2)+S(4)+g*S(8),std::tanh((1+3*g)*S(1)*2),jlimit(-1.f,1.f,tri*(1.5f+2*g))}; o=a[v]; }
        else if(c==1) o=std::sin(w+(1+5*g)*S(v+2.f)+2*g*S(2.f*v+5));
        else if(c==2) o=square(1-t)*(S(3+v+std::round(6*g))+.6f*S(11+2*v-std::round(4*g)));
        else if(c==3) o=(2*std::fmod(t*(1+g*(2+v*.6f)),1.f)-1)*(1-.5f*t);
        else if(c==4) o=std::exp(-t*(5+v+10*g))*(std::sin(w*(12+v*5)*(1-.6f*t))+(r.nextFloat()*2-1)*(.3f+.07f*v));
        else if(c==5) o=std::sin(w+(1+4*g)*S(3.f*v+7));
        else { float q=2+6*(1-g); o=std::round((S(1)+.5f*S(v+3.f))*q)/q; }
        x[i]=o; }
      ff.performRealOnlyForwardTransform(x.data());
      for(int m=0;m<MIPS;++m){ y=x; int hi=jmax(1,512>>m);
        for(int k=0;k<N;++k) if(k==0||(k>hi&&k<N-hi)) y[2*k]=y[2*k+1]=0;
        ff.performRealOnlyInverseTransform(y.data());
        float pk=1.0e-6f; for(int i=0;i<N;++i) pk=jmax(pk,std::abs(y[i]));
        float* d=&wt[((n*FR+f)*MIPS+m)*N]; for(int i=0;i<N;++i) d[i]=y[i]/pk; }
    }
  }
  static float warp(float ph,int m,float a){ if(m==1) ph*=1+a*7; else if(m==2) ph=std::pow(ph,1+a*3); else if(m==3) ph+=a*.5f*std::sin(ph*MathConstants<float>::twoPi*2); return ph-std::floor(ph); }
  float osc(float& ph, float hz, float pos, int o) {
    int m=jlimit(0,MIPS-1,(int)std::ceil(std::log2(jmax(1.f,hz*1024.f/(float)sr))));
    float fp=jlimit(0.f,1.f,pos)*(FR-1); int f=jmin((int)fp,FR-2); float mix=fp-f;
    int i=(int)(warp(ph,wm[o],wa[o])*N)&(N-1); const float* b=wt.data()+tb[o]*FR*MIPS*N;
    float out=b[(f*MIPS+m)*N+i]*(1-mix)+b[((f+1)*MIPS+m)*N+i]*mix;
    if(wm[o]==4) out=std::sin(out*(1+wa[o]*5)*MathConstants<float>::halfPi);
    ph+=hz/(float)sr; ph-=std::floor(ph); return out;
  }
  float gen(int o, Voice& x, float hz, float pos, int mode, int uni, float det) {
    if(mode==0){ float s=0; for(int u=0;u<uni;++u) s+=osc(x.ph[o*3+u],hz*(1+(u-(uni-1)*.5f)*det*.012f),pos,o); return s/std::sqrt((float)uni); }
    int len=smp[o].getNumSamples(); if(len<2) return 0;
    const float* d=smp[o].getReadPointer(0);
    double ratio=hz/261.626*smpSR[o]/sr, start=jlimit(0.f,1.f,pos)*(len-1);
    auto read=[&](double i){ i=std::fmod(i,(double)len); int a=(int)i; float fr=(float)(i-a); return d[a]*(1-fr)+d[(a+1)%len]*fr; };
    if(mode==1){ float out=read(start+x.sp[o]); x.sp[o]+=ratio; return out; }
    float out=0; for(int k=0;k<2;++k){ float ph=x.gp+k*.5f; ph-=std::floor(ph);
      out+=(.5f-.5f*std::cos(MathConstants<float>::twoPi*ph))*read(start+ph*.08*sr*ratio); }
    return out;
  }
  void load(int o, const File& file) {
    AudioFormatManager fm; fm.registerBasicFormats();
    std::unique_ptr<AudioFormatReader> r(fm.createReaderFor(file)); AudioBuffer<float> b;
    if(r){ int len=(int)jmin(r->lengthInSamples,(int64)(r->sampleRate*30)); b.setSize(1,len); r->read(&b,0,len,0,true,false); }
    const ScopedLock sl(getCallbackLock()); smp[o]=std::move(b); if(r) smpSR[o]=r->sampleRate;
  }
  void restoreSamples(){ for(int n=0;n<2;++n){ auto a=StringArray::fromTokens(state.state.getProperty("lfo"+String(n)).toString()," ",""); if(a.size()>=16) for(int i=0;i<16;++i) shape[n][i]=a[i].getFloatValue(); } loadedIr=-1; for(int o=0;o<2;++o) load(o,File(state.state.getProperty("smp"+String(o)).toString())); }
  void loadState(const XmlElement& x){ auto skin=state.state.getProperty("skin"); state.replaceState(ValueTree::fromXml(x)); if(state.state.getProperty("skin").isVoid()&&!skin.isVoid()) state.state.setProperty("skin",skin,nullptr); restoreSamples(); }
  void prepareToPlay(double s,int) override { sr=s; reverb.setSampleRate(s); conv.prepare({s,512,2}); wet.setSize(2,512); sbuf.assign((size_t)(s*2),0.f); sp=0; loadedIr=-1; for(int i=0;i<4;++i){ xf[i].prepare({s,512,2}); xf[i].setType(i%2?dsp::LinkwitzRileyFilterType::highpass:dsp::LinkwitzRileyFilterType::lowpass); xf[i].setCutoffFrequency(i<2?120.f:2500.f); xf[i].reset(); } for(auto& x:voices){x.env.setSampleRate(s); x.env.reset(); x.note=-1;} }
  void releaseResources() override {}
  void midi(const MidiMessage& m) {
    if (m.isNoteOn()) {
      Voice* t=nullptr; for(auto& x:voices) if(!x.env.isActive()){t=&x;break;}
      if(!t){t=&voices[0]; for(auto& x:voices) if(x.age<t->age) t=&x;}
      t->note=m.getNoteNumber(); t->vel=m.getFloatVelocity(); t->age=++counter; t->ic1=t->ic2=0; for(auto& p:t->ph)p=0; t->sp[0]=t->sp[1]=0; t->gp=0; zeromem(t->hl,sizeof(t->hl)); t->hz=(float)MidiMessage::getMidiNoteInHertz(t->note); t->env.noteOn();
    } else if (m.isNoteOff()) { for(auto& x:voices) if(x.note==m.getNoteNumber()){x.note=-1; x.env.noteOff();} }
    else if (m.isAllNotesOff()||m.isAllSoundOff()) for(auto& x:voices){x.note=-1; x.env.noteOff();}
  }
  void processBlock(AudioBuffer<float>& b, MidiBuffer& mb) override {
    ScopedNoDenormals nd; b.clear(); int n=b.getNumSamples();
    keys.processNextMidiBuffer(mb,0,n,true);
    float p[NP]; for(int i=0;i<NP;++i)p[i]=*v[i];
    double bpm=140; const double beats[]={4,2,1,.5,1.0/3,.25}; double len=beats[(int)p[9]], len2=beats[(int)p[56]];
    if(auto* h=getPlayHead()) if(auto pos=h->getPosition()) { if(auto t=pos->getBpm()) bpm=*t; if(pos->getIsPlaying()) if(auto q=pos->getPpqPosition()) { lfo=std::fmod(jmax(0.0,*q),len)/len; lfo2=std::fmod(jmax(0.0,*q),len2)/len2; } }
    for(auto& x:voices) x.env.setParameters({p[15],p[16],p[17],p[18]});
    int notes[8]; static_cast<void>(notes);
    auto it=mb.begin(); Random& rnd=Random::getSystemRandom();
    for(int o=0;o<2;++o){ tb[o]=(int)p[44+o]; wm[o]=(int)p[46+o]; }
    int hold=1+(int)(p[20]*30);
    auto* L=b.getWritePointer(0); auto* R=b.getNumChannels()>1?b.getWritePointer(1):nullptr;
    for(int i=0;i<n;++i) {
      while(it!=mb.end() && (*it).samplePosition<=i) { midi((*it).getMessage()); ++it; }
      float w=shapeAt(0,lfo), w2=shapeAt(1,lfo2); lfo2+=bpm/60.0/len2/sr; lfo2-=std::floor(lfo2);
      lfo+=bpm/60.0/len/sr; lfo-=std::floor(lfo);
      float out=0;
      for(auto& x:voices) { if(!x.env.isActive()) continue;
        float e=x.env.getNextSample();
        float md[8]={0};
        for(int q=0;q<4;++q){ int src=(int)p[32+q*3], dst=(int)p[33+q*3]; md[dst]+=p[34+q*3]*(src==1?w:src==2?e:src==3?x.vel:src==4?w2:0.f); }
        for(int o=0;o<2;++o) wa[o]=jlimit(0.f,1.f,p[48+o]+md[7]);
        float hz=x.hz*std::pow(2.f,md[4]), s=0;
        float h1=hz*std::pow(2.f,std::round(p[2])+(std::round(p[25])+p[26]/100)/12), h2=hz*std::pow(2.f,std::round(p[31])+(std::round(p[5])+p[27]/100)/12);
        s+=p[52]*hp(x,0,p[54],jlimit(0.f,1.f,p[1]+md[5])*.6f*gen(0,x,h1,p[0]+w*p[11]+md[2],(int)p[23],(int)std::round(p[28]),p[6]));
        s+=p[53]*hp(x,1,p[55],jlimit(0.f,1.f,p[4]+md[6])*.6f*gen(1,x,h2,p[3]+w*p[11]+md[3],(int)p[24],(int)std::round(p[29]),p[30]));
        x.gp+=12.5f/(float)sr; x.gp-=std::floor(x.gp);
        s+=p[8]*(rnd.nextFloat()*2-1)*.5f;
        // md[1] move o cutoff
        float oct=(w-1)*p[10]*5+e*p[14]*5+md[1]*5;
        float fc=jlimit(30.f,(float)sr*.45f,p[12]*std::pow(2.f,oct));
        // filtro low-pass por voz
        float g=std::tan(MathConstants<float>::pi*fc/(float)sr), k=1/p[13], a1=1/(1+g*(g+k)), a2=g*a1, v3=s-x.ic2, v1=a1*x.ic1+a2*v3, v2=x.ic2+a2*x.ic1+g*a2*v3;
        x.ic1=2*v1-x.ic1; x.ic2=2*v2-x.ic2;
        // sub passa por fora do filtro para o grave ficar firme
        float sub=p[7]*std::sin(MathConstants<float>::twoPi*x.ph[6]); x.ph[6]+=hz*.5f/(float)sr; x.ph[6]-=std::floor(x.ph[6]);
        out+=(v2+sub)*e*x.vel*.4f;
      }
      if(p[57]>0) out=color(out,(int)p[58],(int)p[59],p[57]);
      float dr=1+p[19]*14; out=std::tanh(out*dr)/std::tanh(jmin(dr,3.f));
      if(++holdN>=hold){held=out;holdN=0;}
      float o_=held; int st=(int)p[62];
      if(st>0&&!sbuf.empty()){ int beat=jlimit(64,(int)sbuf.size(),(int)(sr*60/bpm)), slice=jmax(32,beat>>st);
        if(sp>=beat) sp=0; if(sp<slice) sbuf[(size_t)sp]=held; else o_=sbuf[(size_t)(sp%slice)]; ++sp; }
      L[i]=o_; if(R)R[i]=o_;
    }
    Reverb::Parameters rp; rp.wetLevel=p[21]*.5f; rp.dryLevel=.5f; rp.roomSize=.6f; reverb.setParameters(rp);
    if(R) reverb.processStereo(L,R,n); else reverb.processMono(L,n);
    if(p[60]>0) for(int at=0;at<n;at+=512){ int m=jmin(512,n-at); for(int ch=0;ch<2;++ch) wet.copyFrom(ch,0,b,jmin(ch,b.getNumChannels()-1),at,m);
      auto blk=dsp::AudioBlock<float>(wet).getSubBlock(0,(size_t)m); conv.process(dsp::ProcessContextReplacing<float>(blk));
      for(int ch=0;ch<b.getNumChannels();++ch){ b.applyGain(ch,at,m,1-p[60]*.5f); b.addFrom(ch,at,wet,ch,0,m,p[60]); } }
    b.applyGain(p[22]);
    if(p[50]>.5f){ float amt=p[51], att=1-std::exp(-1/(float)(.003*sr)), rel=1-std::exp(-1/(float)(.09*sr));
      for(int i=0;i<n;++i){ float band[3][2]={};
        for(int c=0;c<(R?2:1);++c){ float in=(c?R:L)[i], rest=xf[1].processSample(c,in); band[0][c]=xf[0].processSample(c,in); band[1][c]=xf[2].processSample(c,rest); band[2][c]=xf[3].processSample(c,rest); }
        float sum[2]={};
        for(int k=0;k<3;++k){ float pk=jmax(std::abs(band[k][0]),std::abs(band[k][1])); lv[k]+=(pk-lv[k])*(pk>lv[k]?att:rel);
          float gn=lv[k]>.0005f?jlimit(.25f,6.f,std::pow(.25f/lv[k],amt*.8f)):1.f; sum[0]+=band[k][0]*gn; sum[1]+=band[k][1]*gn; }
        L[i]=std::tanh(sum[0]*(1.4f+amt))*.97f; if(R) R[i]=std::tanh(sum[1]*(1.4f+amt))*.97f; } }
    int w=wp.load(); for(int i=0;i<n;++i){scope[w]=L[i]; w=(w+1)%N;} wp=w;
  }
  void set(int k,float val){ auto* q=state.getParameter(ps[k].id); q->setValueNotifyingHost(q->convertTo0to1(val)); }
  void preset(int i) {
    for(int k=0;k<NP;++k) if(k!=22) set(k,ps[k].def);
    if(i<0){ resetShapes(); return; }
    if(i>=4){ static const std::vector<std::pair<int,float>> m[]={
      {{44,13},{46,3},{48,.2f},{32,1},{33,7},{34,.7f},{7,.6f},{19,.4f},{12,6000},{28,2}},
      {{44,23},{32,1},{33,2},{34,.9f},{9,2},{7,.5f},{19,.35f}},
      {{44,44},{32,2},{33,4},{34,1},{15,.001f},{16,.18f},{17,0},{19,.5f},{7,.7f},{46,2},{48,.4f}},
      {{44,55},{46,1},{48,.3f},{32,1},{33,7},{34,.5f},{9,4},{19,.6f}},
      {{1,0},{7,1},{16,1.5f},{17,0},{19,.3f}},
      {{44,17},{46,4},{48,.6f},{32,1},{33,7},{34,.5f},{9,5},{19,.8f},{7,.6f},{12,9000},{50,1}},
      {{44,5},{20,.25f},{15,.001f},{16,.12f},{17,.8f}},
      {{44,61},{32,4},{33,4},{34,.08f},{56,5},{21,.2f}},
      {{13,6},{12,500},{14,.8f},{16,.25f},{17,.2f},{19,.5f}},
      {{46,1},{48,.3f},{12,900},{13,8},{32,1},{33,1},{34,.5f},{9,4},{19,.6f}}};
      for(auto& q:m[i-4]) set(q.first,q.second); return; }
    static const float t[4][NP]={
     {.33f,.8f,0,1,.4f,0,.25f,.6f,0,3,.75f,.2f,900,3,0,.005f,.3f,.9f,.1f,.35f,0,.05f,.6f},
     {1,.9f,0,.66f,.5f,12,.3f,.5f,0,4,.6f,.7f,2500,5,0,.005f,.3f,1,.08f,.7f,.15f,.05f,.5f},
     {0,.5f,-1,0,0,0,0,1,0,2,0,0,300,1,0,.005f,.5f,1,.2f,.15f,0,0,.7f},
     {.33f,.8f,0,.33f,.8f,0,.8f,.5f,.03f,1,.25f,0,1200,2,0,.01f,.5f,1,.2f,.4f,0,.1f,.55f}};
    for(int k=0;k<23;++k) set(k,t[i][k]);
    set(28,3); set(29,3); set(30,t[i][6]);
  }
  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override {return true;}
  const String getName() const override {return "Kausth";}
  bool acceptsMidi() const override {return true;} bool producesMidi() const override {return false;}
  double getTailLengthSeconds() const override {return 3;}
  int getNumPrograms() override {return 1;} int getCurrentProgram() override {return 0;}
  void setCurrentProgram(int) override {} const String getProgramName(int) override {return {};} void changeProgramName(int,const String&) override {}
  void getStateInformation(MemoryBlock& m) override { if(auto x=state.copyState().createXml()) copyXmlToBinary(*x,m); }
  void setStateInformation(const void* d,int s) override { if(auto x=getXmlFromBinary(d,s)) loadState(*x); }
};

struct Look : LookAndFeel_V4 {
  Look(){ setColour(Slider::textBoxOutlineColourId,Colours::transparentBlack); setColour(TextButton::buttonColourId,Colour(0xff2b2933)); setColour(ComboBox::backgroundColourId,Colour(0xff2b2933)); }
  void drawRotarySlider(Graphics& g,int x,int y,int w,int h,float pos,float a0,float a1,Slider&) override {
    auto c=Rectangle<int>(x,y,w,h).toFloat().getCentre(); float r=jmin(w,h)*.5f-4, a=a0+pos*(a1-a0);
    g.setColour(Colour(0xff131217)); g.fillEllipse(c.x-r,c.y-r,r*2,r*2);
    g.setColour(accent.darker(1.5f)); g.fillEllipse(c.x-r+6,c.y-r+6,r*2-12,r*2-12);
    Path arc; arc.addCentredArc(c.x,c.y,r-2,r-2,0,a0,a,true);
    g.setColour(accent); g.strokePath(arc,PathStrokeType(3.5f));
    g.setColour(Colours::white); g.drawLine({c,c.getPointOnCircumference(r-8,a)},2.5f);
  }
};

struct Editor : AudioProcessorEditor, Timer {
  Kausth& k; Look look; Slider s[NP]; ComboBox c[NP]; Label l[NP]; int tabOf[NP]={}, tab=0;
  std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[NP];
  std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> ca[NP];
  TextButton kbtn{"KAUSTH MODE"}; std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ka; Image masc=ImageCache::getFromMemory(BinaryData::mascote_png,BinaryData::mascote_pngSize); TextButton tabs[3], prev{"<"}, next{">"}, save{"Salvar"}, skinBtn{"Skin"}, clearBtn{"X"}, smpBtn[2];
  ComboBox presets; Array<File> user;
  MidiKeyboardComponent kb; std::unique_ptr<FileChooser> chooser;
  Image logo=ImageCache::getFromMemory(BinaryData::logo_png,BinaryData::logo_pngSize), skin;
  dsp::FFT fft{11}; float fftData[N*2]={}, bars[72]={};
  static bool isCombo(int i){ return i==23||i==24||(i>=32&&i<44&&(i-32)%3<2)||(i>=44&&i<48)||i==58||i==59||i==61||i==62; }
  static bool isBtn(int i){ return i==50||(i>=52&&i<56); }
  TextButton tg[4], irBtn{"Carregar IR"}, colBtn{"Cor"}; std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ta[4];
  Image fire=ImageCache::getFromMemory(BinaryData::fogo_png,BinaryData::fogo_pngSize); int tick=0; struct Pt{float x=0,y=0,life=0;} pts[70];
  struct Picker : ColourSelector, ChangeListener { std::function<void(Colour)> f;
    Picker():ColourSelector(showColourAtTop|showColourspace){ addChangeListener(this); setSize(260,260); }
    void changeListenerCallback(ChangeBroadcaster*) override { if(f) f(getCurrentColour()); } };
  void applyColour(){ auto t=k.state.state.getProperty("col").toString(); accent=t.isEmpty()?Colour(0xff8b3dff):Colour::fromString(t);
    for(auto& b:tabs) b.setColour(TextButton::buttonOnColourId,accent.darker(.2f));
    for(auto& b:tg) b.setColour(TextButton::buttonOnColourId,accent.darker(.2f)); repaint(); }
  Rectangle<float> gr(int n){ return n?Rectangle<float>(534,438,204,118):Rectangle<float>(276,438,234,118); }
  void mouseDrag(const MouseEvent& e) override { if(tab) return; for(int n=0;n<2;++n){ auto r=gr(n); if(!r.contains(e.mouseDownPosition)) continue;
      int i=jlimit(0,15,roundToInt((e.position.x-r.getX())/r.getWidth()*16)); k.shape[n][i]=jlimit(0.f,1.f,(r.getBottom()-e.position.y)/r.getHeight()); k.saveShapes(); repaint(); } }
  void mouseDown(const MouseEvent& e) override { mouseDrag(e); }
  void paintOverChildren(Graphics& g) override { if(val(50)<.5f) return; int nf=fire.getHeight()/146; if(nf<1) return; g.setOpacity(.35f);
    g.drawImage(fire,0,getHeight()-200,getWidth(),200,0,146*((tick/2)%nf),500,146); }
  static File folder(){ return File::getSpecialLocation(File::userDocumentsDirectory).getChildFile("Kausth Presets"); }
  void put(int i,int t,int x,int y,int w=66,int h=84){ tabOf[i]=t; l[i].setBounds(x,y,w,16);
    if(isCombo(i)) c[i].setBounds(x,y+18,w,26); else s[i].setBounds(x,y+16,w,h); }
  Editor(Kausth& p):AudioProcessorEditor(p),k(p),kb(p.keys,MidiKeyboardComponent::horizontalKeyboard){
    setLookAndFeel(&look);
    for(int i=0;i<NP;++i){
      if(isBtn(i)) continue;
      if(isCombo(i)){ auto items=choices(ps[i].ch);
        if(i==44||i==45){ c[i].addItem(items[0],1); for(int g=0;g<7;++g){ PopupMenu m; for(int v=0;v<10;++v) m.addItem(2+g*10+v,items[1+g*10+v]); c[i].getRootMenu()->addSubMenu(cats[g],m); } }
        else c[i].addItemList(items,1);
        addAndMakeVisible(c[i]);
        ca[i]=std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(k.state,ps[i].id,c[i]); }
      else { s[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag); s[i].setTextBoxStyle(Slider::TextBoxBelow,false,64,15); addAndMakeVisible(s[i]);
        sa[i]=std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(k.state,ps[i].id,s[i]); s[i].setNumDecimalPlacesToDisplay(2); }
      l[i].setText(ps[i].name,dontSendNotification); l[i].setJustificationType(Justification::centred); l[i].setFont(FontOptions(12.f)); addAndMakeVisible(l[i]);
    }
    const char* names[]={"SINTE","EFEITOS","MATRIZ"};
    for(int t=0;t<3;++t){ tabs[t].setButtonText(names[t]); tabs[t].setColour(TextButton::buttonOnColourId,accent.darker(.2f)); tabs[t].onClick=[this,t]{ show(t); }; addAndMakeVisible(tabs[t]); }
    for(int o=0;o<2;++o){ smpBtn[o].setButtonText("Carregar sample"); addAndMakeVisible(smpBtn[o]);
      smpBtn[o].onClick=[this,o]{ pick("Sample","*.wav;*.aif;*.aiff;*.flac;*.mp3",false,[this,o](File f){
        k.state.state.setProperty("smp"+String(o),f.getFullPathName(),nullptr); k.load(o,f); k.set(23+o,jmax(1.f,(float)c[23+o].getSelectedItemIndex())); }); }; }
    skinBtn.onClick=[this]{ pick("Imagem de fundo","*.png;*.jpg;*.jpeg",false,[this](File f){ k.state.state.setProperty("skin",f.getFullPathName(),nullptr); loadSkin(); }); };
    clearBtn.onClick=[this]{ k.state.state.removeProperty("skin",nullptr); loadSkin(); };
    save.onClick=[this]{ folder().createDirectory(); pick("Salvar preset","*.kausth",true,[this](File f){
      if(auto x=k.state.copyState().createXml()) x->writeTo(f.withFileExtension("kausth")); fillPresets(); }); };
    presets.onChange=[this]{ int id=presets.getSelectedId(); if(id==1) k.preset(-1); else if(id>1&&id<100) k.preset(id-2);
      else if(id>=100) if(auto x=parseXML(user[id-100])) { k.loadState(*x); loadSkin(); } };
    prev.onClick=[this]{ step(-1); }; next.onClick=[this]{ step(1); };
    for(Component* q:{(Component*)&presets,(Component*)&prev,(Component*)&next,(Component*)&save,(Component*)&skinBtn,(Component*)&clearBtn,(Component*)&kb}) addAndMakeVisible(q);
    kbtn.setClickingTogglesState(true); kbtn.setColour(TextButton::buttonOnColourId,Colour(0xffd12aa8)); addChildComponent(kbtn);
    ka=std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(k.state,"kmode",kbtn);
    const int ids[]={52,53,54,55}; const char* nm[]={"ON","ON","Cortar grave A","Cortar grave B"};
    for(int i=0;i<4;++i){ tg[i].setButtonText(nm[i]); tg[i].setClickingTogglesState(true); addChildComponent(tg[i]); ta[i]=std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(k.state,ps[ids[i]].id,tg[i]); }
    addChildComponent(irBtn); addAndMakeVisible(colBtn);
    irBtn.onClick=[this]{ pick("Impulse response","*.wav;*.aif;*.aiff",false,[this](File f){ k.state.state.setProperty("irfile",f.getFullPathName(),nullptr); k.set(61,3); k.loadedIr=-1; }); };
    colBtn.onClick=[this]{ auto p_=std::make_unique<Picker>(); p_->setCurrentColour(accent,dontSendNotification);
      Component::SafePointer<Editor> safe(this);
      p_->f=[safe](Colour col){ if(safe){ safe->k.state.state.setProperty("col",col.toString(),nullptr); safe->applyColour(); } };
      CallOutBox::launchAsynchronously(std::move(p_),colBtn.getBounds(),this); };
    fillPresets(); layoutAll(); applyColour(); loadSkin(); setSize(1000,740); show(0); startTimerHz(30);
  }
  ~Editor() override { setLookAndFeel(nullptr); }
  void fillPresets(){ presets.clear(dontSendNotification); presets.addSectionHeading("Fabrica");
    presets.addItem("Init (padrao)",1);
    auto sub=[this](const char* n,std::initializer_list<std::pair<int,const char*>> l){ PopupMenu m; for(auto& q:l) m.addItem(q.first,q.second); presets.getRootMenu()->addSubMenu(n,m); };
    sub("Bass",{{2,"Wobble"},{4,"Sub"},{5,"Reese"},{10,"808 Sub"}}); sub("Growl",{{3,"Growl"},{6,"Monster Growl"},{7,"Vowel Talk"},{11,"Tearout"}}); sub("Leads",{{12,"Lead Gamer 8-bit"},{13,"Lead Gamer Arcade"},{14,"Lead Acida"},{15,"Acid Squelch"}}); sub("FX",{{8,"Gun Shot"},{9,"Metal Screech"}});
    user=folder().findChildFiles(File::findFiles,false,"*.kausth"); presets.addSectionHeading("Meus presets");
    for(int i=0;i<user.size();++i) presets.addItem(user[i].getFileNameWithoutExtension(),100+i);
    presets.setTextWhenNothingSelected("Init (padrao)"); }
  void step(int d){ int n=presets.getNumItems(), i=jmax(0,presets.getSelectedItemIndex()); presets.setSelectedItemIndex((i+d+n)%n); }
  void pick(String title,String pattern,bool saving,std::function<void(File)> done){
    chooser=std::make_unique<FileChooser>(title,saving?folder():File(),pattern);
    chooser->launchAsync((saving?FileBrowserComponent::saveMode:FileBrowserComponent::openMode)|FileBrowserComponent::canSelectFiles,
      [this,done,saving](const FileChooser& f){ auto r=f.getResult(); if(r!=File()&&(saving||r.existsAsFile())){ done(r); repaint(); } }); }
  void layoutAll(){
    int left[]={23,0,1,2,25,26,28,6,48,46}, right[]={24,3,4,31,5,27,29,30,49,47};
    for(int o=0;o<2;++o){ int* a=o?right:left; int x=o?480:170;
      put(a[0],0,x+8,112,130); smpBtn[o].setBounds(x+150,130,142,26);
      for(int i=1;i<9;++i) put(a[i],0,x+8+((i-1)%5)*57,i<6?234:318,56,68);
      put(a[9],0,x+179,318,112); put(44+o,0,x+110,60,145); }
    put(7,0,57,130); put(8,0,57,230);
    put(12,0,797,240); put(13,0,900,240); put(14,0,848,330,66,64);
    for(int i=0;i<4;++i) put(15+i,0,14+i*61,562,58,68);
    put(9,0,272,562,78,68); put(10,0,352,562,78,68); put(11,0,432,562,78,68); put(56,0,594,562,84,68);
    for(int i=19;i<22;++i) put(i,1,24+(i-19)*120,110,100,120);
    put(62,1,550,130,90); put(57,1,672,130,90,110); put(58,1,775,130,90); put(59,1,875,130,105);
    put(61,1,30,320,180); put(60,1,230,310,80,70); irBtn.setBounds(340,338,140,28);
    for(int q=0;q<4;++q){ int y=130+q*105; put(32+q*3,2,140,y,200); put(33+q*3,2,380,y,200); put(34+q*3,2,630,y-10); }
    put(51,1,80,550,100,70); kbtn.setBounds(30,470,200,70);
    tg[0].setBounds(432,77,34,22); tg[1].setBounds(742,77,34,22); tg[2].setBounds(390,130,150,34); tg[3].setBounds(390,176,150,34); colBtn.setBounds(903,18,32,28);
    put(22,-1,936,0,60,56); l[22].setVisible(false);
    for(int t=0;t<3;++t) tabs[t].setBounds(220+t*84,18,80,28);
    prev.setBounds(482,18,28,28); presets.setBounds(512,18,190,28); next.setBounds(704,18,28,28);
    save.setBounds(738,18,64,28); skinBtn.setBounds(815,18,56,28); clearBtn.setBounds(873,18,28,28);
    kb.setBounds(10,662,980,70);
  }
  void show(int t){ tab=t; tg[0].setVisible(t==0); tg[1].setVisible(t==0); tg[2].setVisible(t==1); tg[3].setVisible(t==1); irBtn.setVisible(t==1); kbtn.setVisible(t==1); for(int i=0;i<NP;++i){ bool on=tabOf[i]<0||tabOf[i]==t; s[i].setVisible(on&&!isCombo(i)); c[i].setVisible(on&&isCombo(i)); l[i].setVisible(on&&i!=22); }
    for(int o=0;o<2;++o) smpBtn[o].setVisible(t==0); for(int i=0;i<3;++i) tabs[i].setToggleState(i==t,dontSendNotification); repaint(); }
  void loadSkin(){ skin=ImageFileFormat::loadFrom(File(k.state.state.getProperty("skin").toString())); repaint(); }
  void resized() override {}
  void timerCallback() override {
    int w=k.wp.load(); zeromem(fftData,sizeof(fftData));
    for(int i=0;i<N;++i) fftData[i]=k.scope[(w+i)%N].load()*(.5f-.5f*std::cos(MathConstants<float>::twoPi*i/N));
    fft.performFrequencyOnlyForwardTransform(fftData);
    for(int i=0;i<72;++i){ int bin=(int)std::pow(2.f,1+i/71.f*8.5f);
      float lv=jlimit(0.f,1.f,(Decibels::gainToDecibels(fftData[bin]/512.f,-70.f)+70)/70); bars[i]=jmax(lv,bars[i]*.82f); }
    ++tick; auto& rnd=Random::getSystemRandom();
    for(auto& q:pts){ if(q.life>0){ q.y-=.015f; q.x+=(rnd.nextFloat()-.5f)*.01f; q.life-=.04f; }
      else { int b=rnd.nextInt(72); if(bars[b]>.25f&&rnd.nextInt(5)==0) q={b/72.f,.5f-bars[b]*.4f,1}; } }
    repaint();
  }
  float val(int i){ return k.v[i]->load(); }
  void panel(Graphics& g,int x,int y,int w,int h,const String& title){
    g.setColour(Colour(0xe625232c)); g.fillRoundedRectangle((float)x,(float)y,(float)w,(float)h,8);
    g.setColour(accent.darker(.2f)); g.fillRoundedRectangle(x+8.f,y+7.f,4,14,2);
    g.setColour(Colours::white); g.setFont(FontOptions(13.f,Font::bold)); g.drawText(title,x+18,y+5,w-20,18,Justification::left); }
  void screen(Graphics& g,Rectangle<float> r,std::function<float(float)> fn){
    g.setColour(Colour(0xff08070c)); g.fillRoundedRectangle(r,5); Path p;
    for(int i=0;i<=200;++i){ float t=i/200.f, y=r.getBottom()-4-jlimit(0.f,1.f,fn(t))*(r.getHeight()-8), x=r.getX()+t*r.getWidth(); if(i) p.lineTo(x,y); else p.startNewSubPath(x,y); }
    g.setColour(accent.brighter(.2f)); g.strokePath(p,PathStrokeType(2)); }
  void spectrum(Graphics& g,Rectangle<float> r){
    g.setColour(Colour(0xff08070c)); g.fillRoundedRectangle(r,5);
    g.setGradientFill(ColourGradient(accent.withRotatedHue(.15f),0,r.getY(),accent.darker(.2f),0,r.getBottom(),false));
    float step=(r.getWidth()-8)/72; for(int i=0;i<72;++i){ float h=1+bars[i]*(r.getHeight()*.45f); g.fillRect(r.getX()+4+i*step,r.getCentreY()-h,step*.6f,h*2); }
    for(auto& q:pts) if(q.life>0&&q.y>0){ g.setColour(accent.brighter(.8f).withAlpha(jmin(1.f,q.life))); g.fillEllipse(r.getX()+q.x*r.getWidth(),r.getY()+q.y*r.getHeight(),3,3); } }
  void paint(Graphics& g) override {
    g.fillAll(Colour(0xff15141a));
    if(skin.isValid()){ g.drawImage(skin,getLocalBounds().toFloat(),RectanglePlacement::fillDestination); g.fillAll(Colours::black.withAlpha(.55f)); }
    g.drawImageWithin(logo,10,8,46,48,RectanglePlacement::centred);
    g.setColour(Colours::white); g.setFont(FontOptions(26.f,Font::bold)); g.drawText("KAUSTH",62,8,150,48,Justification::centredLeft);
    if(tab==0){
      panel(g,10,74,150,332,"SUB / RUIDO");
      for(int o=0;o<2;++o){ int x=o?480:170; panel(g,x,74,300,332,o?"OSCILADOR B":"OSCILADOR A");
        int mode=(int)val(23+o); float pos=val(o?3:0)*(FR-1); auto& b=k.smp[o];
        g.setColour(Colour(0xff08070c)); g.fillRoundedRectangle(x+8.f,164,284,66,5);
        int tn=(int)val(44+o), w=(int)val(46+o); float amt=val(48+o);
        auto wave=[&](float t,float ps_){ if(mode>0) return b.getNumSamples()>1 ? b.getSample(0,(int)(t*(b.getNumSamples()-1))) : 0.f;
          int f=jmin((int)ps_,FR-2), i=(int)(Kausth::warp(t,w,amt)*N)&(N-1); float m=ps_-f; const float* d=k.wt.data()+tn*FR*MIPS*N;
          float y=d[f*MIPS*N+i]*(1-m)+d[(f+1)*MIPS*N+i]*m; return w==4?std::sin(y*(1+amt*5)*MathConstants<float>::halfPi):y; };
        for(int j=8;j>=-1;--j){ Path p; float ps_=j<0?pos:j/8.f*(FR-1), d=j<0?pos/(FR-1)*8:(float)j;
          for(int q=0;q<=110;++q){ float X=x+14+d*5+q*2.1f, Y=212-d*4-wave(q/110.f,ps_)*13; if(q) p.lineTo(X,Y); else p.startNewSubPath(X,Y); }
          g.setColour(j<0?Colour(0xffe0b3ff):accent.withAlpha(.3f)); g.strokePath(p,PathStrokeType(j<0?2.f:1.f)); } }
      panel(g,790,74,200,332,"FILTRO");
      float cut=val(12), q=val(13);
      screen(g,{798.f,104.f,184.f,126.f},[=](float t){ float r=20*std::pow(1000.f,t)/cut; return .55f*(1/std::sqrt(square(1-r*r)+square(r/q))); });
      panel(g,10,414,250,240,"ENVELOPE");
      float a=val(15),d=val(16),su=val(17),re=val(18), tot=a+d+re+1;
      screen(g,{18.f,438.f,234.f,118.f},[=](float t){ float x=t*tot; return x<a?x/a : x<a+d?1-(1-su)*(x-a)/d : x<a+d+1?su : su*(1-(x-a-d-1)/re); });
      panel(g,268,414,250,240,"LFO 1  (arraste)"); panel(g,526,414,220,240,"LFO 2  (arraste)");
      for(int n=0;n<2;++n){ auto r=gr(n); screen(g,r,[this,n](float t){ return k.shapeAt(n,t*.9999); });
        g.setColour(Colours::white); for(int i=0;i<16;++i) g.fillEllipse(r.getX()+i*r.getWidth()/16-2,r.getBottom()-4-k.shape[n][i].load()*(r.getHeight()-8)-2,4,4); }
      panel(g,754,414,236,240,"SPECTRUM"); spectrum(g,{762.f,438.f,220.f,208.f});
    } else if(tab==1){ panel(g,10,74,640,200,"EFEITOS"); panel(g,660,74,330,200,"COLOR BASS"); panel(g,10,282,480,130,"CONVOLVER");
      panel(g,10,420,480,234,"KAUSTH MODE"); g.drawImageWithin(masc,245,426,240,224,RectanglePlacement::centred);
      panel(g,500,282,490,372,"SPECTRUM"); spectrum(g,{508.f,308.f,474.f,338.f}); }
    else { panel(g,10,74,980,580,"MATRIZ DE MODULACAO  (fonte > destino > quantidade)"); }
  }
};
AudioProcessorEditor* Kausth::createEditor(){ return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter(){ return new Kausth(); }
