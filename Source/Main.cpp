#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using namespace juce;
struct P { const char* id; const char* name; float lo, hi, def; };
static const P ps[] = {
 {"pos1","WT 1",0,1,.33f},{"lvl1","Osc 1",0,1,.8f},{"oct1","Oitava",-2,2,0},{"pos2","WT 2",0,1,1},{"lvl2","Osc 2",0,1,.4f},{"semi2","Semi",-24,24,0},{"det","Unison",0,1,.25f},{"sub","Sub",0,1,.6f},{"noise","Ruido",0,1,0},
 {"rate","Rate",0,5,3},{"lfocut","Wobble",0,1,.6f},{"lfopos","LFO WT",0,1,.2f},
 {"cut","Cutoff",30,18000,400},{"res","Reso",.5f,10,2},{"envcut","Env Filtro",0,1,0},{"a","Attack",.001f,4,.005f},{"d","Decay",.01f,4,.3f},{"s","Sustain",0,1,.9f},{"r","Release",.01f,5,.1f},
 {"drive","Distorcao",0,1,.35f},{"crush","Downsample",0,1,0},{"verb","Reverb",0,1,.05f},{"gain","Master",0,1,.6f}};
constexpr int NP = 23, N = 2048, MIPS = 10, FR = 4;

struct Voice { int note=-1; float vel=0, ph[7]={}, ic1=0, ic2=0; ADSR env; uint32 age=0; };

struct Kausth : AudioProcessor {
  AudioProcessorValueTreeState state; std::atomic<float>* v[NP];
  std::vector<float> wt; Voice voices[8]; uint32 counter=0; double sr=44100, lfo=0;
  Reverb reverb; MidiKeyboardState keys; float held=0; int holdN=0;
  std::atomic<float> scope[N]; std::atomic<int> wp{0};

  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& p : ps) {
      if (String(p.id)=="rate") l.add(std::make_unique<AudioParameterChoice>(ParameterID{p.id,1}, p.name, StringArray{"1/1","1/2","1/4","1/8","1/8T","1/16"}, 3));
      else { NormalisableRange<float> r(p.lo,p.hi, (String(p.id)=="oct1"||String(p.id)=="semi2")?1.f:0.f);
        if (String(p.id)=="cut") r.setSkewForCentre(800);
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
  void prepareToPlay(double s,int) override { sr=s; reverb.setSampleRate(s); for(auto& x:voices){x.env.setSampleRate(s); x.env.reset(); x.note=-1;} }
  void releaseResources() override {}
  void midi(const MidiMessage& m) {
    if (m.isNoteOn()) {
      Voice* t=nullptr; for(auto& x:voices) if(!x.env.isActive()){t=&x;break;}
      if(!t){t=&voices[0]; for(auto& x:voices) if(x.age<t->age) t=&x;}
      t->note=m.getNoteNumber(); t->vel=m.getFloatVelocity(); t->age=++counter; t->ic1=t->ic2=0; for(auto& p:t->ph)p=0; t->env.noteOn();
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
        float e=x.env.getNextSample(); int nn=x.note>=0?x.note:-1;
        if(nn>=0) x.ph[6]=(float)MidiMessage::getMidiNoteInHertz(nn);
        float hz=x.ph[6], s=0;
        float h1=hz*std::pow(2.f,std::round(p[2])), h2=hz*std::pow(2.f,p[5]/12.f);
        float d=p[6]*.012f, wp1=p[0]+w*p[11], wp2=p[3]+w*p[11];
        s+=p[1]*.5f*(osc(x.ph[0],h1,wp1)+osc(x.ph[1],h1*(1+d),wp1));
        s+=p[4]*.5f*(osc(x.ph[2],h2,wp2)+osc(x.ph[3],h2*(1-d),wp2));
        s+=p[8]*(rnd.nextFloat()*2-1)*.5f;
        // filtro low-pass por voz
        float oct=(w-1)*p[10]*5+e*p[14]*5;
        float fc=jlimit(30.f,(float)sr*.45f,p[12]*std::pow(2.f,oct));
        float g=std::tan(MathConstants<float>::pi*fc/(float)sr), k=1/p[13], a1=1/(1+g*(g+k)), a2=g*a1, v3=s-x.ic2, v1=a1*x.ic1+a2*v3, v2=x.ic2+a2*x.ic1+g*a2*v3;
        x.ic1=2*v1-x.ic1; x.ic2=2*v2-x.ic2;
        // sub passa por fora do filtro para o grave ficar firme
        float sub=p[7]*std::sin(MathConstants<float>::twoPi*x.ph[4]); x.ph[4]+=h1*.5f/(float)sr; x.ph[4]-=std::floor(x.ph[4]);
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
  void preset(int i) {
    static const float t[4][NP]={
     {.33f,.8f,0,1,.4f,0,.25f,.6f,0,3,.75f,.2f,900,3,0,.005f,.3f,.9f,.1f,.35f,0,.05f,.6f},
     {1,.9f,0,.66f,.5f,12,.3f,.5f,0,4,.6f,.7f,2500,5,0,.005f,.3f,1,.08f,.7f,.15f,.05f,.5f},
     {0,.5f,-1,0,0,0,0,1,0,2,0,0,300,1,0,.005f,.5f,1,.2f,.15f,0,0,.7f},
     {.33f,.8f,0,.33f,.8f,0,.8f,.5f,.03f,1,.25f,0,1200,2,0,.01f,.5f,1,.2f,.4f,0,.1f,.55f}};
    for(int k=0;k<NP;++k){auto* q=state.getParameter(ps[k].id); q->setValueNotifyingHost(q->convertTo0to1(t[i][k]));}
  }
  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override {return true;}
  const String getName() const override {return "Kausth";}
  bool acceptsMidi() const override {return true;} bool producesMidi() const override {return false;}
  double getTailLengthSeconds() const override {return 3;}
  int getNumPrograms() override {return 1;} int getCurrentProgram() override {return 0;}
  void setCurrentProgram(int) override {} const String getProgramName(int) override {return {};} void changeProgramName(int,const String&) override {}
  void getStateInformation(MemoryBlock& m) override { if(auto x=state.copyState().createXml()) copyXmlToBinary(*x,m); }
  void setStateInformation(const void* d,int s) override { if(auto x=getXmlFromBinary(d,s)) state.replaceState(ValueTree::fromXml(*x)); }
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
  Kausth& k; Look look; Slider s[NP]; Label l[NP];
  std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> att[NP];
  TextButton skinBtn{"Escolher skin"}, clearBtn{"Tirar skin"}; ComboBox presets;
  MidiKeyboardComponent kb; std::unique_ptr<FileChooser> chooser;
  Image logo=ImageCache::getFromMemory(BinaryData::logo_png,BinaryData::logo_pngSize), skin;
  dsp::FFT fft{11}; float fftData[N*2]={}, bars[72]={};
  Editor(Kausth& p):AudioProcessorEditor(p),k(p),kb(p.keys,MidiKeyboardComponent::horizontalKeyboard){
    setLookAndFeel(&look);
    for(int i=0;i<NP;++i){ s[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag); s[i].setTextBoxStyle(Slider::TextBoxBelow,false,70,16);
      att[i]=std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(k.state,ps[i].id,s[i]);
      s[i].setNumDecimalPlacesToDisplay(2);
      l[i].setText(ps[i].name,dontSendNotification); l[i].setJustificationType(Justification::centred); l[i].setFont(FontOptions(13.f));
      addAndMakeVisible(s[i]); addAndMakeVisible(l[i]); }
    presets.addItemList({"Wobble","Growl","Sub","Reese"},1); presets.setTextWhenNothingSelected("Presets");
    presets.onChange=[this]{ if(presets.getSelectedId()>0) k.preset(presets.getSelectedId()-1); };
    skinBtn.onClick=[this]{ chooser=std::make_unique<FileChooser>("Imagem de fundo",File(),"*.png;*.jpg;*.jpeg");
      chooser->launchAsync(FileBrowserComponent::openMode|FileBrowserComponent::canSelectFiles,[this](const FileChooser& f){
        if(f.getResult().existsAsFile()){ k.state.state.setProperty("skin",f.getResult().getFullPathName(),nullptr); loadSkin(); }}); };
    clearBtn.onClick=[this]{ k.state.state.removeProperty("skin",nullptr); loadSkin(); };
    for(Component* c:{(Component*)&presets,(Component*)&skinBtn,(Component*)&clearBtn,(Component*)&kb}) addAndMakeVisible(c);
    loadSkin(); setSize(960,620); startTimerHz(30);
  }
  ~Editor() override { setLookAndFeel(nullptr); }
  void loadSkin(){ skin=ImageFileFormat::loadFrom(File(k.state.state.getProperty("skin").toString())); repaint(); }
  void resized() override {
    presets.setBounds(620,20,120,28); skinBtn.setBounds(750,20,110,28); clearBtn.setBounds(865,20,80,28);
    for(int i=0;i<NP;++i){ int row=i<12?0:1, col=i<12?i:i-12; int x=12+col*78+(row?col>=7?43:0:0), y=row?420:290;
      l[i].setBounds(x,y,78,18); s[i].setBounds(x,y+18,78,84); }
    kb.setBounds(12,540,936,70);
  }
  void timerCallback() override {
    int w=k.wp.load(); zeromem(fftData,sizeof(fftData));
    for(int i=0;i<N;++i) fftData[i]=k.scope[(w+i)%N].load()*(.5f-.5f*std::cos(MathConstants<float>::twoPi*i/N));
    fft.performFrequencyOnlyForwardTransform(fftData);
    for(int i=0;i<72;++i){ int bin=(int)std::pow(2.f,1+i/71.f*8.5f);
      float lv=jlimit(0.f,1.f,(Decibels::gainToDecibels(fftData[bin]/512.f,-70.f)+70)/70); bars[i]=jmax(lv,bars[i]*.82f); }
    repaint(12,70,936,190);
  }
  void paint(Graphics& g) override {
    g.fillAll(Colour(0xff1c1b21));
    if(skin.isValid()){ g.drawImage(skin,getLocalBounds().toFloat(),RectanglePlacement::fillDestination); g.fillAll(Colours::black.withAlpha(.6f)); }
    g.drawImageWithin(logo,12,8,52,54,RectanglePlacement::centred);
    g.setColour(Colours::white); g.setFont(FontOptions(30.f,Font::bold)); g.drawText("KAUSTH",74,8,200,54,Justification::centredLeft);
    g.setColour(Colour(0xf0050408)); g.fillRoundedRectangle(12,70,936,190,8);
    g.setGradientFill(ColourGradient(Colour(0xffff2d8a),0,100,Colour(0xff6a1bff),0,230,false));
    for(int i=0;i<72;++i){ float h=2+bars[i]*84; g.fillRoundedRectangle(20+i*12.8f,165-h,6,h*2,3); }
    g.setColour(Colour(0xffb58cff)); g.setFont(FontOptions(14.f,Font::bold));
    g.drawText("Osciladores",12,268,200,18,Justification::left); g.drawText("LFO",714,268,100,18,Justification::left);
    g.drawText("Filtro e envelope",12,398,200,18,Justification::left); g.drawText("Efeitos",601,398,100,18,Justification::left);
  }
};
AudioProcessorEditor* Kausth::createEditor(){ return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter(){ return new Kausth(); }
