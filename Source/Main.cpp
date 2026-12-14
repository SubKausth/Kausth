#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using namespace juce;
struct P { const char* id; const char* name; float lo, hi, def; const char* ch=nullptr; };
#define WTM "Wavetable|Sample|Granular"
#define SRC "-|LFO|Envelope|Velocity"
#define DST "-|Cutoff|WT A|WT B|Pitch|Volume A|Volume B"
#define SLOT(n) {"src" n,"Fonte",0,3,0,SRC},{"dst" n,"Destino",0,6,0,DST},{"amt" n,"Quantidade",-1,1,0}
static const P ps[] = {
 {"pos1","WT Pos",0,1,.33f},{"lvl1","Volume",0,1,.8f},{"oct1","Oitava",-2,2,0},{"pos2","WT Pos",0,1,.66f},{"lvl2","Volume",0,1,0},{"semi2","Semi",-24,24,0},{"det","Detune",0,1,.2f},{"sub","Sub",0,1,0},{"noise","Ruido",0,1,0},
 {"rate","Rate",0,5,3},{"lfocut","Wobble",0,1,0},{"lfopos","LFO WT",0,1,0},
 {"cut","Cutoff",30,18000,18000},{"res","Reso",.5f,10,.7f},{"envcut","Env Filtro",0,1,0},{"a","Attack",.001f,4,.005f},{"d","Decay",.01f,4,.3f},{"s","Sustain",0,1,1},{"r","Release",.01f,5,.1f},
 {"drive","Distorcao",0,1,0},{"crush","Downsample",0,1,0},{"verb","Reverb",0,1,0},{"gain","Master",0,1,.6f},
 {"mode1","Modo",0,2,0,WTM},{"mode2","Modo",0,2,0,WTM},{"semi1","Semi",-24,24,0},{"fine1","Fine",-100,100,0},{"fine2","Fine",-100,100,0},{"uni1","Unison",1,3,1},{"uni2","Unison",1,3,1},{"det2","Detune",0,1,.2f},{"oct2","Oitava",-2,2,0},
 SLOT("1"),SLOT("2"),SLOT("3"),SLOT("4")};
constexpr int NP = 44, N = 2048, MIPS = 10, FR = 4;

struct Voice { int note=-1; float vel=0, hz=0, gp=0, ph[7]={}, ic1=0, ic2=0; double sp[2]={}; ADSR env; uint32 age=0; };

struct Kausth : AudioProcessor {
  AudioProcessorValueTreeState state; std::atomic<float>* v[NP];
  std::vector<float> wt; Voice voices[8]; uint32 counter=0; double sr=44100, lfo=0;
  Reverb reverb; MidiKeyboardState keys; float held=0; int holdN=0;
  AudioBuffer<float> smp[2]; double smpSR[2]={44100,44100}; std::atomic<float> scope[N]; std::atomic<int> wp{0};

  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& p : ps) {
      String id(p.id);
      if (id=="rate") l.add(std::make_unique<AudioParameterChoice>(ParameterID{p.id,1}, p.name, StringArray{"1/1","1/2","1/4","1/8","1/8T","1/16"}, 3));
      else if (p.ch) l.add(std::make_unique<AudioParameterChoice>(ParameterID{p.id,1}, p.name, StringArray::fromTokens(p.ch,"|",""), (int)p.def));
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
    wt.assign(FR*MIPS*N,0.f);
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
  }
  float osc(float& ph, float hz, float pos) {
    int m=jlimit(0,MIPS-1,(int)std::ceil(std::log2(jmax(1.f,hz*1024.f/(float)sr))));
    float fp=jlimit(0.f,1.f,pos)*(FR-1); int f=jmin((int)fp,FR-2); float mix=fp-f;
    int i=(int)(ph*N)&(N-1);
    float out=wt[(f*MIPS+m)*N+i]*(1-mix)+wt[((f+1)*MIPS+m)*N+i]*mix;
    ph+=hz/(float)sr; ph-=std::floor(ph); return out;
  }
  float gen(int o, Voice& x, float hz, float pos, int mode, int uni, float det) {
    if(mode==0){ float s=0; for(int u=0;u<uni;++u) s+=osc(x.ph[o*3+u],hz*(1+(u-(uni-1)*.5f)*det*.012f),pos); return s/std::sqrt((float)uni); }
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
  void restoreSamples(){ for(int o=0;o<2;++o) load(o,File(state.state.getProperty("smp"+String(o)).toString())); }
  void loadState(const XmlElement& x){ auto skin=state.state.getProperty("skin"); state.replaceState(ValueTree::fromXml(x)); if(state.state.getProperty("skin").isVoid()&&!skin.isVoid()) state.state.setProperty("skin",skin,nullptr); restoreSamples(); }
  void prepareToPlay(double s,int) override { sr=s; reverb.setSampleRate(s); for(auto& x:voices){x.env.setSampleRate(s); x.env.reset(); x.note=-1;} }
  void releaseResources() override {}
  void midi(const MidiMessage& m) {
    if (m.isNoteOn()) {
      Voice* t=nullptr; for(auto& x:voices) if(!x.env.isActive()){t=&x;break;}
      if(!t){t=&voices[0]; for(auto& x:voices) if(x.age<t->age) t=&x;}
      t->note=m.getNoteNumber(); t->vel=m.getFloatVelocity(); t->age=++counter; t->ic1=t->ic2=0; for(auto& p:t->ph)p=0; t->sp[0]=t->sp[1]=0; t->gp=0; t->hz=(float)MidiMessage::getMidiNoteInHertz(t->note); t->env.noteOn();
    } else if (m.isNoteOff()) { for(auto& x:voices) if(x.note==m.getNoteNumber()){x.note=-1; x.env.noteOff();} }
    else if (m.isAllNotesOff()||m.isAllSoundOff()) for(auto& x:voices){x.note=-1; x.env.noteOff();}
  }
  void processBlock(AudioBuffer<float>& b, MidiBuffer& mb) override {
    ScopedNoDenormals nd; b.clear(); int n=b.getNumSamples();
    keys.processNextMidiBuffer(mb,0,n,true);
    float p[NP]; for(int i=0;i<NP;++i)p[i]=*v[i];
    double bpm=140; const double beats[]={4,2,1,.5,1.0/3,.25}; double len=beats[(int)p[9]];
    if(auto* h=getPlayHead()) if(auto pos=h->getPosition()) { if(auto t=pos->getBpm()) bpm=*t; if(pos->getIsPlaying()) if(auto q=pos->getPpqPosition()) lfo=std::fmod(jmax(0.0,*q),len)/len; }
    for(auto& x:voices) x.env.setParameters({p[15],p[16],p[17],p[18]});
    int notes[8]; static_cast<void>(notes);
    auto it=mb.begin(); Random& rnd=Random::getSystemRandom();
    int hold=1+(int)(p[20]*30);
    auto* L=b.getWritePointer(0); auto* R=b.getNumChannels()>1?b.getWritePointer(1):nullptr;
    for(int i=0;i<n;++i) {
      while(it!=mb.end() && (*it).samplePosition<=i) { midi((*it).getMessage()); ++it; }
      float w=.5f-.5f*std::cos(MathConstants<float>::twoPi*(float)lfo);
      lfo+=bpm/60.0/len/sr; lfo-=std::floor(lfo);
      float out=0;
      for(auto& x:voices) { if(!x.env.isActive()) continue;
        float e=x.env.getNextSample();
        float md[7]={0};
        for(int q=0;q<4;++q){ int src=(int)p[32+q*3], dst=(int)p[33+q*3]; md[dst]+=p[34+q*3]*(src==1?w:src==2?e:src==3?x.vel:0.f); }
        float hz=x.hz*std::pow(2.f,md[4]), s=0;
        float h1=hz*std::pow(2.f,std::round(p[2])+(std::round(p[25])+p[26]/100)/12), h2=hz*std::pow(2.f,std::round(p[31])+(std::round(p[5])+p[27]/100)/12);
        s+=jlimit(0.f,1.f,p[1]+md[5])*.6f*gen(0,x,h1,p[0]+w*p[11]+md[2],(int)p[23],(int)std::round(p[28]),p[6]);
        s+=jlimit(0.f,1.f,p[4]+md[6])*.6f*gen(1,x,h2,p[3]+w*p[11]+md[3],(int)p[24],(int)std::round(p[29]),p[30]);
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
      float dr=1+p[19]*14; out=std::tanh(out*dr)/std::tanh(jmin(dr,3.f));
      if(++holdN>=hold){held=out;holdN=0;}
      L[i]=held; if(R)R[i]=held;
    }
    Reverb::Parameters rp; rp.wetLevel=p[21]*.5f; rp.dryLevel=.5f; rp.roomSize=.6f; reverb.setParameters(rp);
    if(R) reverb.processStereo(L,R,n); else reverb.processMono(L,n);
    b.applyGain(p[22]);
    int w=wp.load(); for(int i=0;i<n;++i){scope[w]=L[i]; w=(w+1)%N;} wp=w;
  }
  void set(int k,float val){ auto* q=state.getParameter(ps[k].id); q->setValueNotifyingHost(q->convertTo0to1(val)); }
  void preset(int i) {
    for(int k=0;k<NP;++k) if(k!=22) set(k,ps[k].def);
    if(i<0) return;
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
    g.setColour(Colour(0xff3d1a6e)); g.fillEllipse(c.x-r+6,c.y-r+6,r*2-12,r*2-12);
    Path arc; arc.addCentredArc(c.x,c.y,r-2,r-2,0,a0,a,true);
    g.setColour(Colour(0xff8b3dff)); g.strokePath(arc,PathStrokeType(3.5f));
    g.setColour(Colours::white); g.drawLine({c,c.getPointOnCircumference(r-8,a)},2.5f);
  }
};

struct Editor : AudioProcessorEditor, Timer {
  Kausth& k; Look look; Slider s[NP]; ComboBox c[NP]; Label l[NP]; int tabOf[NP]={}, tab=0;
  std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[NP];
  std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> ca[NP];
  TextButton tabs[3], prev{"<"}, next{">"}, save{"Salvar"}, skinBtn{"Skin"}, clearBtn{"X"}, smpBtn[2];
  ComboBox presets; Array<File> user;
  MidiKeyboardComponent kb; std::unique_ptr<FileChooser> chooser;
  Image logo=ImageCache::getFromMemory(BinaryData::logo_png,BinaryData::logo_pngSize), skin;
  dsp::FFT fft{11}; float fftData[N*2]={}, bars[72]={};
  static bool isCombo(int i){ return i==23||i==24||(i>=32&&(i-32)%3<2); }
  static File folder(){ return File::getSpecialLocation(File::userDocumentsDirectory).getChildFile("Kausth Presets"); }
  void put(int i,int t,int x,int y,int w=66,int h=84){ tabOf[i]=t; l[i].setBounds(x,y,w,16);
    if(isCombo(i)) c[i].setBounds(x,y+18,w,26); else s[i].setBounds(x,y+16,w,h); }
  Editor(Kausth& p):AudioProcessorEditor(p),k(p),kb(p.keys,MidiKeyboardComponent::horizontalKeyboard){
    setLookAndFeel(&look);
    for(int i=0;i<NP;++i){
      if(isCombo(i)){ c[i].addItemList(StringArray::fromTokens(ps[i].ch,"|",""),1); addAndMakeVisible(c[i]);
        ca[i]=std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(k.state,ps[i].id,c[i]); }
      else { s[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag); s[i].setTextBoxStyle(Slider::TextBoxBelow,false,64,15); addAndMakeVisible(s[i]);
        sa[i]=std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(k.state,ps[i].id,s[i]); s[i].setNumDecimalPlacesToDisplay(2); }
      l[i].setText(ps[i].name,dontSendNotification); l[i].setJustificationType(Justification::centred); l[i].setFont(FontOptions(12.f)); addAndMakeVisible(l[i]);
    }
    const char* names[]={"SINTE","EFEITOS","MATRIZ"};
    for(int t=0;t<3;++t){ tabs[t].setButtonText(names[t]); tabs[t].setColour(TextButton::buttonOnColourId,Colour(0xff6a1bff)); tabs[t].onClick=[this,t]{ show(t); }; addAndMakeVisible(tabs[t]); }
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
    fillPresets(); layoutAll(); loadSkin(); setSize(1000,660); show(0); startTimerHz(30);
  }
  ~Editor() override { setLookAndFeel(nullptr); }
  void fillPresets(){ presets.clear(dontSendNotification); presets.addSectionHeading("Fabrica");
    presets.addItemList({"Init (padrao)","Wobble","Growl","Sub","Reese"},1);
    user=folder().findChildFiles(File::findFiles,false,"*.kausth"); presets.addSectionHeading("Meus presets");
    for(int i=0;i<user.size();++i) presets.addItem(user[i].getFileNameWithoutExtension(),100+i);
    presets.setTextWhenNothingSelected("Init (padrao)"); }
  void step(int d){ int n=presets.getNumItems(), i=jmax(0,presets.getSelectedItemIndex()); presets.setSelectedItemIndex((i+d+n)%n); }
  void pick(String title,String pattern,bool saving,std::function<void(File)> done){
    chooser=std::make_unique<FileChooser>(title,saving?folder():File(),pattern);
    chooser->launchAsync((saving?FileBrowserComponent::saveMode:FileBrowserComponent::openMode)|FileBrowserComponent::canSelectFiles,
      [this,done,saving](const FileChooser& f){ auto r=f.getResult(); if(r!=File()&&(saving||r.existsAsFile())){ done(r); repaint(); } }); }
  void layoutAll(){
    int left[]={23,0,1,2,25,26,28,6}, right[]={24,3,4,31,5,27,29,30};
    for(int o=0;o<2;++o){ int* a=o?right:left; int x=o?480:170;
      put(a[0],0,x+8,112,130); smpBtn[o].setBounds(x+150,130,142,26);
      for(int i=1;i<8;++i) put(a[i],0,x+8+((i-1)%4)*72,i<5?234:318,66,68); }
    put(7,0,57,130); put(8,0,57,230);
    put(12,0,797,240); put(13,0,900,240); put(14,0,848,330,66,64);
    for(int i=15;i<19;++i) put(i,0,18+(i-15)*84,490,66,66);
    put(9,0,390,490,66,66); put(10,0,470,490,66,66); put(11,0,550,490,66,66);
    for(int i=19;i<22;++i) put(i,1,190+(i-19)*250,130,120,140);
    for(int q=0;q<4;++q){ int y=130+q*105; put(32+q*3,2,140,y,200); put(33+q*3,2,380,y,200); put(34+q*3,2,630,y-10); }
    put(22,-1,928,0,66,56); l[22].setVisible(false);
    for(int t=0;t<3;++t) tabs[t].setBounds(220+t*84,18,80,28);
    prev.setBounds(482,18,28,28); presets.setBounds(512,18,190,28); next.setBounds(704,18,28,28);
    save.setBounds(738,18,64,28); skinBtn.setBounds(815,18,56,28); clearBtn.setBounds(873,18,28,28);
    kb.setBounds(10,582,980,70);
  }
  void show(int t){ tab=t; for(int i=0;i<NP;++i){ bool on=tabOf[i]<0||tabOf[i]==t; s[i].setVisible(on&&!isCombo(i)); c[i].setVisible(on&&isCombo(i)); l[i].setVisible(on&&i!=22); }
    for(int o=0;o<2;++o) smpBtn[o].setVisible(t==0); for(int i=0;i<3;++i) tabs[i].setToggleState(i==t,dontSendNotification); repaint(); }
  void loadSkin(){ skin=ImageFileFormat::loadFrom(File(k.state.state.getProperty("skin").toString())); repaint(); }
  void resized() override {}
  void timerCallback() override {
    int w=k.wp.load(); zeromem(fftData,sizeof(fftData));
    for(int i=0;i<N;++i) fftData[i]=k.scope[(w+i)%N].load()*(.5f-.5f*std::cos(MathConstants<float>::twoPi*i/N));
    fft.performFrequencyOnlyForwardTransform(fftData);
    for(int i=0;i<72;++i){ int bin=(int)std::pow(2.f,1+i/71.f*8.5f);
      float lv=jlimit(0.f,1.f,(Decibels::gainToDecibels(fftData[bin]/512.f,-70.f)+70)/70); bars[i]=jmax(lv,bars[i]*.82f); }
    repaint();
  }
  float val(int i){ return k.v[i]->load(); }
  void panel(Graphics& g,int x,int y,int w,int h,const String& title){
    g.setColour(Colour(0xe625232c)); g.fillRoundedRectangle((float)x,(float)y,(float)w,(float)h,8);
    g.setColour(Colour(0xff6a1bff)); g.fillRoundedRectangle(x+8.f,y+7.f,4,14,2);
    g.setColour(Colours::white); g.setFont(FontOptions(13.f,Font::bold)); g.drawText(title,x+18,y+5,w-20,18,Justification::left); }
  void screen(Graphics& g,Rectangle<float> r,std::function<float(float)> fn){
    g.setColour(Colour(0xff08070c)); g.fillRoundedRectangle(r,5); Path p;
    for(int i=0;i<=200;++i){ float t=i/200.f, y=r.getBottom()-4-jlimit(0.f,1.f,fn(t))*(r.getHeight()-8), x=r.getX()+t*r.getWidth(); if(i) p.lineTo(x,y); else p.startNewSubPath(x,y); }
    g.setColour(Colour(0xffa855ff)); g.strokePath(p,PathStrokeType(2)); }
  void spectrum(Graphics& g,Rectangle<float> r){
    g.setColour(Colour(0xff08070c)); g.fillRoundedRectangle(r,5);
    g.setGradientFill(ColourGradient(Colour(0xffff2d8a),0,r.getY(),Colour(0xff6a1bff),0,r.getBottom(),false));
    float step=(r.getWidth()-8)/72; for(int i=0;i<72;++i){ float h=1+bars[i]*(r.getHeight()*.45f); g.fillRect(r.getX()+4+i*step,r.getCentreY()-h,step*.6f,h*2); } }
  void paint(Graphics& g) override {
    g.fillAll(Colour(0xff15141a));
    if(skin.isValid()){ g.drawImage(skin,getLocalBounds().toFloat(),RectanglePlacement::fillDestination); g.fillAll(Colours::black.withAlpha(.55f)); }
    g.drawImageWithin(logo,10,8,46,48,RectanglePlacement::centred);
    g.setColour(Colours::white); g.setFont(FontOptions(26.f,Font::bold)); g.drawText("KAUSTH",62,8,150,48,Justification::centredLeft);
    if(tab==0){
      panel(g,10,74,150,332,"SUB / RUIDO");
      for(int o=0;o<2;++o){ int x=o?480:170; panel(g,x,74,300,332,o?"OSCILADOR B":"OSCILADOR A");
        int mode=(int)val(23+o); float pos=val(o?3:0)*(FR-1); auto& b=k.smp[o];
        screen(g,{x+8.f,164.f,284.f,66.f},[&](float t){
          if(mode>0) return b.getNumSamples()>1 ? .5f+.5f*b.getSample(0,(int)(t*(b.getNumSamples()-1))) : .5f;
          int f=jmin((int)pos,FR-2), i=(int)(t*(N-1)); float m=pos-f;
          return .5f+.48f*(k.wt[f*MIPS*N+i]*(1-m)+k.wt[(f+1)*MIPS*N+i]*m); }); }
      panel(g,790,74,200,332,"FILTRO");
      float cut=val(12), q=val(13);
      screen(g,{798.f,104.f,184.f,126.f},[=](float t){ float r=20*std::pow(1000.f,t)/cut; return .55f*(1/std::sqrt(square(1-r*r)+square(r/q))); });
      panel(g,10,414,360,160,"ENVELOPE");
      float a=val(15),d=val(16),su=val(17),re=val(18), tot=a+d+re+1;
      screen(g,{18.f,438.f,344.f,48.f},[=](float t){ float x=t*tot; return x<a?x/a : x<a+d?1-(1-su)*(x-a)/d : x<a+d+1?su : su*(1-(x-a-d-1)/re); });
      panel(g,380,414,250,160,"LFO / WOBBLE");
      const float cyc[]={1,2,4,8,12,16}; float n=cyc[(int)val(9)];
      screen(g,{388.f,438.f,234.f,48.f},[=](float t){ return .5f-.5f*std::cos(MathConstants<float>::twoPi*t*n); });
      panel(g,640,414,350,160,"SPECTRUM"); spectrum(g,{648.f,438.f,334.f,128.f});
    } else if(tab==1){ panel(g,10,74,980,230,"EFEITOS"); panel(g,10,314,980,260,"SPECTRUM"); spectrum(g,{18.f,340.f,964.f,226.f}); }
    else { panel(g,10,74,980,500,"MATRIZ DE MODULACAO  (fonte > destino > quantidade)"); }
  }
};
AudioProcessorEditor* Kausth::createEditor(){ return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter(){ return new Kausth(); }
