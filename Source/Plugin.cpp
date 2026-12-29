#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <climits>
using Buf = juce::AudioBuffer<float>;
using juce::String;

static const juce::StringArray fxNames { "BackVerb", "StutterVox", "ThrowVox", "DeepVox", "HighVox", "Tapestop", "Doubler" };
static const juce::StringArray knobNames { "feedback", "saturation", "width", "air", "size", "tone", "darken", "level" };
enum { BackVerb, Stutter, Throw, Deep, High, TapeStop, Doubler };
enum { Fb, Sat, Width, Air, Size, Tone, Dark, Level };
// which knobs each effect uses (bit = knob index)
static const int masks[] = { 0xFD, 0xB7, 0xF7, 0xF6, 0xBE, 0xF2, 0xBC };
static const float defaults[] = { 35, 0, 30, 0, 50, 50, 0, 70 };
static String paramId (int fx, int k) { return fxNames[fx] + "_" + knobNames[k]; }

struct Region { int start, end, fx; };

static float readAt (const float* d, int n, double pos)
{
    if (pos < 0 || pos >= n - 1) return 0.0f;
    int i = (int) pos; float f = (float) (pos - i);
    return d[i] + f * (d[i + 1] - d[i]);
}

static Buf pitchShift (const Buf& in, double sr, float semis, float delayMs = 0)
{
    int n = in.getNumSamples(); Buf out (2, n);
    double win = 0.05 * sr, ratio = std::pow (2.0, semis / 12.0), extra = delayMs * 0.001 * sr;
    for (int c = 0; c < 2; ++c)
    {
        double p = 0;
        for (int i = 0; i < n; ++i)
        {
            double p2 = std::fmod (p + 0.5, 1.0);
            auto* d = in.getReadPointer (c);
            out.setSample (c, i, (float) (readAt (d, n, i - extra - p * win) * std::sin (juce::MathConstants<double>::pi * p)
                                        + readAt (d, n, i - extra - p2 * win) * std::sin (juce::MathConstants<double>::pi * p2)));
            p += (1.0 - ratio) / win; p -= std::floor (p);
        }
    }
    return out;
}

// saturation, tone, darken, air, width, level
static void shape (Buf& b, double sr, const float* v)
{
    int n = b.getNumSamples();
    auto coef = [sr] (double hz) { return (float) (1.0 - std::exp (-juce::MathConstants<double>::twoPi * hz / sr)); };
    float drive = 1 + v[Sat] * 0.08f, t = v[Tone] / 100, air = v[Air] / 50;
    float split = coef (1500), airC = coef (7000), darkC = coef (20000.0 * std::pow (0.06, v[Dark] / 100.0));
    for (int c = 0; c < 2; ++c)
    {
        float lo = 0, al = 0, dk = 0; auto* d = b.getWritePointer (c);
        for (int i = 0; i < n; ++i)
        {
            float x = d[i];
            if (v[Sat] > 0) x = std::tanh (x * drive) / std::sqrt (drive);
            lo += split * (x - lo); x = lo * (1.5f - t) + (x - lo) * (0.5f + t);
            al += airC * (x - al); x += air * (x - al);
            if (v[Dark] > 0) { dk += darkC * (x - dk); x = dk; }
            d[i] = x;
        }
    }
    int lag = (int) (v[Width] * 0.00012 * sr);
    auto* l = b.getWritePointer (0); auto* r = b.getWritePointer (1);
    if (lag > 0) for (int i = n - 1; i >= 0; --i) r[i] = i >= lag ? r[i - lag] : 0.0f;
    b.applyGain (v[Level] / 70.0f);
    juce::ignoreUnused (l);
}

// Renders one painted region into out. vocal = untouched source.
static void applyFx (const Buf& vocal, Buf& out, double sr, Region r, const float* v)
{
    int len = r.end - r.start, total = out.getNumSamples();
    if (len < 64) return;
    float fb = v[Fb] / 100, size = v[Size] / 100;
    bool replace = r.fx == Stutter || r.fx == TapeStop;

    int tail = 0;
    if (r.fx == BackVerb) tail = (int) ((0.3 + 2.0 * size) * sr);
    if (r.fx == Throw) tail = (int) ((0.08 + 0.6 * size) * 8 * sr);
    if (r.fx == Doubler) tail = (int) (0.1 * sr);

    Buf src (2, len + tail); src.clear();
    for (int c = 0; c < 2; ++c) src.copyFrom (c, 0, vocal, c, r.start, len);
    Buf wet; wet.makeCopyOf (src);
    int n = wet.getNumSamples(), place = r.start;

    if (r.fx == BackVerb)
    {
        wet.reverse (0, len);
        juce::Reverb verb; verb.setSampleRate (sr);
        verb.setParameters ({ 0.35f + 0.6f * fb, 0.4f, 0.6f, 0.0f, 1.0f, 0.0f });
        verb.processStereo (wet.getWritePointer (0), wet.getWritePointer (1), n);
        wet.reverse (0, n);          // swell now leads into the phrase
        place = r.start - tail;
    }
    else if (r.fx == Throw)
    {
        int d = (int) ((0.08 + 0.6 * size) * sr);
        wet.clear();
        for (int c = 0; c < 2; ++c)
            for (int i = d; i < n; ++i)
                wet.setSample (c, i, src.getSample (c, i - d) + wet.getSample (c, i - d) * fb * 0.85f);
    }
    else if (r.fx == Stutter)
    {
        int slice = juce::jmin (len, (int) ((0.03 + 0.25 * size) * sr)), fade = (int) (0.003 * sr);
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < len; ++i)
            {
                int j = i % slice;
                float env = juce::jmin (1.0f, j / (float) fade, (slice - j) / (float) fade);
                wet.setSample (c, i, src.getSample (c, j) * env * std::pow (0.6f + 0.4f * fb, (float) (i / slice)));
            }
    }
    else if (r.fx == Deep || r.fx == High)
        wet = pitchShift (src, sr, (r.fx == Deep ? -1.0f : 1.0f) * (1 + 11 * size));
    else if (r.fx == TapeStop)
    {
        int stop = (int) (len * (0.25 + 0.75 * size)), from = len - stop;
        for (int c = 0; c < 2; ++c)
        {
            double pos = from;
            for (int i = from; i < len; ++i)
            {
                float speed = 1.0f - (i - from) / (float) stop;
                wet.setSample (c, i, readAt (src.getReadPointer (c), len, pos) * std::sqrt (speed));
                pos += speed;
            }
        }
    }
    else // Doubler
    {
        auto a = pitchShift (src, sr, 0.06f + 0.14f * size, 12 + 20 * size);
        auto b = pitchShift (src, sr, -0.06f - 0.14f * size, 20 + 25 * size);
        wet.copyFrom (0, 0, a, 0, 0, n); wet.copyFrom (1, 0, b, 1, 0, n);
    }

    shape (wet, sr, v);
    int fade = juce::jmin ((int) (0.005 * sr), len / 2);
    for (int c = 0; c < 2; ++c)
    {
        if (replace) // crossfade the dry vocal out under the effect
            for (int i = 0; i < len; ++i)
            {
                float g = juce::jmin (1.0f, i / (float) fade, (len - i) / (float) fade);
                out.setSample (c, r.start + i, out.getSample (c, r.start + i) * (1 - g) + wet.getSample (c, i) * g);
            }
        else
            for (int i = 0; i < n; ++i)
                if (place + i >= 0 && place + i < total)
                    out.addSample (c, place + i, wet.getSample (c, i));
    }
}

class Processor : public juce::AudioProcessor, private juce::Timer
{
public:
    juce::AudioProcessorValueTreeState state { *this, nullptr, "QVoxFX", layout() };
    Buf vocal, rendered;
    std::vector<Region> regions;
    juce::SpinLock lock;
    std::atomic<int> pos { 0 };
    std::atomic<bool> playing { false }, dirty { false };
    double sr = 44100;
    juce::File file;
    String info { "Load a vocal to begin" };

    Processor() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                                   .withOutput ("Out", juce::AudioChannelSet::stereo())) { startTimerHz (10); }
    ~Processor() override { stopTimer(); }

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        for (int f = 0; f < 7; ++f)
            for (int k = 0; k < 8; ++k)
                l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { paramId (f, k), 1 },
                       fxNames[f] + " " + knobNames[k], 0.0f, 100.0f, defaults[k]));
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "gain", 1 }, "Output dB", -24.0f, 12.0f, 0.0f));
        return l;
    }

    void load (const juce::File& f)
    {
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> rd (fm.createReaderFor (f));
        if (rd == nullptr || rd->lengthInSamples < 64 || rd->lengthInSamples > rd->sampleRate * 600) { info = "Could not load (max 10 min)"; return; }
        int in = (int) rd->lengthInSamples;
        Buf raw (2, in + 8); raw.clear();
        rd->read (&raw, 0, in, 0, true, true);
        double ratio = rd->sampleRate / sr;
        Buf res (2, (int) (in / ratio));
        for (int c = 0; c < 2; ++c)
        {
            if (ratio == 1.0) { res.copyFrom (c, 0, raw, c, 0, res.getNumSamples()); continue; }
            juce::LagrangeInterpolator interp;
            interp.process (ratio, raw.getReadPointer (c), res.getWritePointer (c), res.getNumSamples(), in + 8, 0);
        }
        { const juce::SpinLock::ScopedLockType sl (lock); playing = false; rendered.setSize (0, 0); }
        vocal = std::move (res); file = f; info = f.getFileName(); pos = 0;
        regions.clear(); cuts.clear(); muted.clear(); history.clear();
        capture = false; synced = false; loopA = 0; loopB = 0; render();
    }

    // live capture from the DAW: sample 0 of the waveform = project start
    Buf take, delta;
    std::atomic<bool> capture { true }, synced { true }, hostPlaying { false }, loop { false };
    std::atomic<int> loopA { 0 }, loopB { 0 };
    int newLo = INT_MAX, newHi = 0;
    bool stale = false, unsaved = false;

    int first = INT_MAX, last = 0; // where the audio starts and ends
    void findAudio (int lo, int hi)
    {
        for (int c = 0; c < vocal.getNumChannels(); ++c)
        {
            auto* d = vocal.getReadPointer (c);
            for (int i = lo; i < hi; ++i)
                if (std::abs (d[i]) > 0.001f) { first = juce::jmin (first, i); last = juce::jmax (last, i + 1); }
        }
    }
    void fillTake()
    {
        const juce::SpinLock::ScopedLockType sl (lock);
        take.setSize (2, (int) (sr * 480)); take.clear(); // 8 minutes
        for (int c = 0; c < 2; ++c)
            if (vocal.getNumSamples() > 0) take.copyFrom (c, 0, vocal, c, 0, juce::jmin (take.getNumSamples(), vocal.getNumSamples()));
        newLo = INT_MAX; newHi = 0;
    }
    void clearWave()
    {
        { const juce::SpinLock::ScopedLockType sl (lock); playing = false; rendered.setSize (0, 0); delta.setSize (0, 0); }
        vocal.setSize (0, 0); file = juce::File(); regions.clear(); cuts.clear(); muted.clear(); history.clear();
        pos = 0; loopA = 0; loopB = 0; first = INT_MAX; last = 0;
    }
    void setCapture (bool on)
    {
        if (on && ! synced) { clearWave(); fillTake(); synced = true; }
        capture = on;
        info = on ? "Capture on: press Play in Cubase" : "Capture off: waveform locked";
    }
    void timerCallback() override
    {
        int lo, hi;
        { const juce::SpinLock::ScopedLockType sl (lock); lo = newLo; hi = newHi; newLo = INT_MAX; newHi = 0; }
        if (hi > lo)
        {
            int chunk = (int) (sr * 10), len = juce::jmin (take.getNumSamples(), (hi / chunk + 1) * chunk);
            if (len > vocal.getNumSamples()) vocal.setSize (2, len, true, true);
            for (int c = 0; c < 2; ++c) vocal.copyFrom (c, lo, take, c, lo, hi - lo);
            stale = unsaved = true;
            findAudio (lo, hi);
        }
        else if (stale && ! hostPlaying) { stale = false; render(); }
    }

    std::vector<int> cuts;
    std::vector<std::pair<int, int>> muted;
    struct Snap { std::vector<Region> r; std::vector<int> c; std::vector<std::pair<int, int>> m; };
    std::vector<Snap> history;
    void push() { history.push_back ({ regions, cuts, muted }); }
    void undo()
    {
        if (history.empty()) return;
        regions = history.back().r; cuts = history.back().c; muted = history.back().m;
        history.pop_back(); dirty = true;
    }

    void render()
    {
        dirty = false;
        int n = vocal.getNumSamples();
        first = INT_MAX; last = 0;
        if (n == 0) return;
        findAudio (0, n);
        Buf base; base.makeCopyOf (vocal);
        for (auto& m : muted)
            if (m.second > m.first) base.clear (m.first, juce::jmin (n, m.second) - m.first);
        Buf out (2, n + (int) (5 * sr)); out.clear();
        for (int c = 0; c < 2; ++c) out.copyFrom (c, 0, base, c, 0, n);
        for (auto r : regions)
        {
            float v[8];
            for (int k = 0; k < 8; ++k) v[k] = state.getRawParameterValue (paramId (r.fx, k))->load();
            for (int k : { Sat, Width, Air, Dark }) if (! ((masks[r.fx] >> k) & 1)) v[k] = 0;
            applyFx (base, out, sr, r, v);
        }
        Buf diff; diff.makeCopyOf (out); // what the effects add to the live track
        for (int c = 0; c < 2; ++c) diff.addFrom (c, 0, vocal, c, 0, n, -1.0f);
        const juce::SpinLock::ScopedLockType sl (lock);
        rendered = std::move (out); delta = std::move (diff);
    }

    bool writeWav (const juce::File& f, const Buf& b, int bits)
    {
        if (b.getNumSamples() == 0) return false;
        f.deleteFile();
        auto stream = f.createOutputStream();
        if (stream == nullptr) return false;
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> w (wav.createWriterFor (stream.get(), sr, 2, bits, {}, 0));
        if (w == nullptr) return false;
        stream.release();
        return w->writeFromAudioSampleBuffer (b, 0, b.getNumSamples());
    }
    bool exportWav (const juce::File& f)
    {
        Buf out; out.makeCopyOf (rendered);
        out.applyGain (outputGain());
        return writeWav (f, out, 24);
    }
    float outputGain() { return juce::Decibels::decibelsToGain (state.getRawParameterValue ("gain")->load()); }

    void restore (const juce::File& f, double oldRate)
    {
        auto r = regions; auto c = cuts; auto m = muted;
        load (f);
        double k = sr / oldRate; int n = vocal.getNumSamples();
        auto at = [k, n] (int x) { return juce::jlimit (0, n, (int) (x * k)); };
        for (auto x : r) regions.push_back ({ at (x.start), at (x.end), x.fx });
        for (int x : c) cuts.push_back (at (x));
        for (auto x : m) muted.push_back ({ at (x.first), at (x.second) });
        render();
    }
    void prepareToPlay (double rate, int) override
    {
        if (rate != sr)
        {
            double old = sr; sr = rate;
            bool c = capture, y = synced;
            if (file.existsAsFile()) { restore (file, old); capture = c; synced = y; }
            else clearWave();
            fillTake();
        }
        else if (take.getNumSamples() == 0) fillTake();
    }
    void releaseResources() override {}
    void processBlock (Buf& b, juce::MidiBuffer&) override
    {
        juce::int64 host = -1;
        if (auto* head = getPlayHead())
            if (auto where = head->getPosition())
                if (where->getIsPlaying())
                    if (auto t = where->getTimeInSamples()) host = std::max<juce::int64> (0, *t);
        hostPlaying = host >= 0;
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked()) return;
        int num = b.getNumSamples(), chans = juce::jmin (2, b.getNumChannels());
        if (host >= 0 && synced)
        {
            playing = false;
            if (capture && host < take.getNumSamples())
            {
                int at = (int) host, n = juce::jmin (num, take.getNumSamples() - at);
                for (int c = 0; c < 2; ++c) take.copyFrom (c, at, b, juce::jmin (c, chans - 1), 0, n);
                newLo = juce::jmin (newLo, at); newHi = juce::jmax (newHi, at + n);
            }
            if (host < delta.getNumSamples())
            {
                pos = (int) host;
                int n = juce::jmin (num, delta.getNumSamples() - (int) host);
                for (int c = 0; c < chans; ++c) b.addFrom (c, 0, delta, c, (int) host, n);
            }
            else pos = (int) juce::jmin (host, (juce::int64) take.getNumSamples());
            b.applyGain (outputGain());
            return;
        }
        if (! playing) return; // pass input through
        b.clear();
        bool looping = loop && loopB > loopA;
        int end = looping ? juce::jmin (loopB.load(), rendered.getNumSamples()) : rendered.getNumSamples();
        int p = pos;
        if (looping && (p < loopA || p >= end)) p = loopA;
        int n = juce::jmin (num, end - p);
        if (n <= 0) { playing = false; pos = 0; return; }
        for (int c = 0; c < chans; ++c) b.copyFrom (c, 0, rendered, c, p, n);
        b.applyGain (outputGain());
        pos = p + n;
    }

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        if (synced && unsaved && vocal.getNumSamples() > 0)
        {
            auto dir = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory).getChildFile ("QVoxFX");
            dir.createDirectory();
            auto f = dir.getChildFile ("capture_" + juce::Uuid().toString() + ".wav");
            if (writeWav (f, vocal, 32)) { file = f; unsaved = false; }
        }
        String r, c, m;
        for (auto x : regions) r << x.start << " " << x.end << " " << x.fx << ";";
        for (int x : cuts) c << x << ";";
        for (auto x : muted) m << x.first << " " << x.second << ";";
        auto tree = state.copyState();
        tree.setProperty ("file", file.getFullPathName(), nullptr);
        tree.setProperty ("regions", r, nullptr);
        tree.setProperty ("cuts", c, nullptr);
        tree.setProperty ("muted", m, nullptr);
        tree.setProperty ("rate", sr, nullptr);
        tree.setProperty ("synced", synced.load(), nullptr);
        tree.setProperty ("capture", capture.load(), nullptr);
        if (auto xml = tree.createXml()) copyXmlToBinary (*xml, dest);
    }
    void setStateInformation (const void* data, int size) override
    {
        auto xml = getXmlFromBinary (data, size);
        if (xml == nullptr) return;
        state.replaceState (juce::ValueTree::fromXml (*xml));
        juce::File f (state.state["file"].toString());
        if (! f.existsAsFile()) return;
        auto items = [this] (const char* key) { return juce::StringArray::fromTokens (state.state[key].toString(), ";", ""); };
        regions.clear(); cuts.clear(); muted.clear();
        for (auto& i : items ("regions"))
        {
            auto t = juce::StringArray::fromTokens (i, " ", "");
            if (t.size() == 3) regions.push_back ({ t[0].getIntValue(), t[1].getIntValue(), juce::jlimit (0, 6, t[2].getIntValue()) });
        }
        for (auto& i : items ("cuts")) if (i.isNotEmpty()) cuts.push_back (i.getIntValue());
        for (auto& i : items ("muted"))
        {
            auto t = juce::StringArray::fromTokens (i, " ", "");
            if (t.size() == 2) muted.push_back ({ t[0].getIntValue(), t[1].getIntValue() });
        }
        bool y = state.state.getProperty ("synced", false), c = state.state.getProperty ("capture", false);
        restore (f, state.state.getProperty ("rate", sr));
        synced = y; capture = c; fillTake();
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "QVoxFX"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
};

static juce::Colour fxColour (int f) { return juce::Colour::fromHSV (f / 7.0f, 0.6f, 0.95f, 1.0f); }
static const juce::Colour accent (0xff33d6c8), panel (0xff1b1f2a), ink (0xffe8ecf4);

struct Look : juce::LookAndFeel_V4
{
    Look()
    {
        setColour (juce::Slider::textBoxTextColourId, ink);
        setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        setColour (juce::Label::textColourId, ink.withAlpha (0.7f));
        setColour (juce::TextButton::textColourOffId, ink);
        setColour (juce::TextButton::textColourOnId, juce::Colours::black);
    }
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float t, float a0, float a1, juce::Slider&) override
    {
        auto c = juce::Rectangle<int> (x, y, w, h).toFloat().getCentre();
        float r = juce::jmin (w, h) * 0.5f - 3, a = a0 + t * (a1 - a0);
        for (int i = 0; i <= 10; ++i) // scale ticks
        {
            float ta = a0 + i * (a1 - a0) / 10;
            g.setColour (i <= t * 10 ? accent : ink.withAlpha (0.25f));
            g.drawLine ({ c.getPointOnCircumference (r - 3, ta), c.getPointOnCircumference (r + 2, ta) }, 2.0f);
        }
        float body = r - 7;
        auto cap = juce::Rectangle<float> (body * 2, body * 2).withCentre (c);
        g.setColour (juce::Colours::black.withAlpha (0.5f)); g.fillEllipse (cap.translated (0, 4));
        g.setGradientFill ({ juce::Colour (0xff596072), c.x, cap.getY(), juce::Colour (0xff181b23), c.x, cap.getBottom(), false });
        g.fillEllipse (cap);
        for (int i = 0; i < 28; ++i) // grip ridges
        {
            float ga = a + i * juce::MathConstants<float>::twoPi / 28;
            g.setColour (juce::Colours::black.withAlpha (0.45f));
            g.drawLine ({ c.getPointOnCircumference (body * 0.82f, ga), c.getPointOnCircumference (body, ga) }, 1.5f);
        }
        auto top = cap.reduced (body * 0.24f);
        g.setGradientFill ({ juce::Colour (0xff2b303d), top.getX(), top.getY(), juce::Colour (0xff6a7286), top.getRight(), top.getBottom(), false });
        g.fillEllipse (top);
        g.setColour (juce::Colours::white);
        g.drawLine ({ c.getPointOnCircumference (body * 0.25f, a), c.getPointOnCircumference (body * 0.72f, a) }, 3.0f);
    }
    void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (1);
        auto col = b.getToggleState() ? b.findColour (juce::TextButton::buttonOnColourId) : juce::Colour (0xff2a3040);
        col = col.brighter (down ? 0.3f : over ? 0.12f : 0.0f);
        g.setGradientFill ({ col.brighter (0.08f), 0, r.getY(), col.darker (0.15f), 0, r.getBottom(), false });
        g.fillRoundedRectangle (r, 7);
        g.setColour (juce::Colours::white.withAlpha (0.08f)); g.drawRoundedRectangle (r, 7, 1);
    }
};

class Editor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget,
               private juce::Timer, private juce::ScrollBar::Listener
{
public:
    Editor (Processor& pr) : AudioProcessorEditor (pr), p (pr)
    {
        setLookAndFeel (&look);
        for (auto* b : tools()) { addAndMakeVisible (b); b->setColour (juce::TextButton::buttonOnColourId, accent); }
        for (int f = 0; f < 7; ++f)
        {
            auto& b = fxB[f]; b.setButtonText (fxNames[f]); addAndMakeVisible (b);
            b.setColour (juce::TextButton::buttonOnColourId, fxColour (f));
            b.onClick = [this, f] { select (f); };
        }
        for (int k = 0; k < 9; ++k) // 8 effect knobs + output
        {
            knobs[k].setSliderStyle (juce::Slider::RotaryVerticalDrag);
            knobs[k].setTextBoxStyle (juce::Slider::TextBoxBelow, false, 64, 18);
            labels[k].setText (k < 8 ? knobNames[k].toUpperCase() : String ("OUTPUT dB"), juce::dontSendNotification);
            labels[k].setJustificationType (juce::Justification::centred);
            addAndMakeVisible (knobs[k]); addAndMakeVisible (labels[k]);
        }
        output = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.state, "gain", knobs[8]);
        addAndMakeVisible (bar); bar.addListener (this);
        loadB.onClick = [this] { choose (juce::FileBrowserComponent::openMode, [this] (juce::File f) { open (f); }); };
        exportB.onClick = [this] { choose (juce::FileBrowserComponent::saveMode, [this] (juce::File f) {
            p.info = p.exportWav (f.withFileExtension ("wav")) ? "Exported" : "Export failed"; }); };
        playB.onClick = [this] { if (p.pos < startAt()) p.pos = startAt(); p.playing = ! p.playing; }; // keeps position
        paintB.onClick = [this] { selectMode = false; };
        selectB.onClick = [this] { selectMode = true; };
        captureB.onClick = [this] { p.setCapture (! p.capture); selA = selB = 0; };
        loopB.onClick = [this] { p.loop = ! p.loop; if (p.loop) p.info = "Loop on: click a painted section, then Play"; };
        sliceB.onClick = [this] { slice(); };
        deleteB.onClick = [this] { if (selB > selA) { p.push(); p.muted.push_back ({ selA, selB }); p.dirty = true; } };
        undoB.onClick = [this] { p.undo(); };
        outB.onClick = [this] { setZoom (zoom / 2); };
        inB.onClick = [this] { setZoom (zoom * 2); };
        setResizable (true, true); setResizeLimits (900, 520, 1800, 1100);
        setSize (980, 600); select (0); startTimerHz (30);
    }
    ~Editor() override { setLookAndFeel (nullptr); }

    bool isInterestedInFileDrag (const juce::StringArray& f) override { return juce::File (f[0]).hasFileExtension ("wav;aif;aiff;flac"); }
    void filesDropped (const juce::StringArray& f, int, int) override { open (juce::File (f[0])); }

    void paint (juce::Graphics& g) override
    {
        g.setGradientFill ({ juce::Colour (0xff222838), 0, 0, juce::Colour (0xff0d0f15), 0, (float) getHeight(), false });
        g.fillAll();
        g.setColour (accent); g.setFont (juce::FontOptions (24.0f, juce::Font::bold));
        g.drawText ("QVoxFX", 16, 8, 140, 30, juce::Justification::left);
        g.setColour (ink.withAlpha (0.6f)); g.setFont (juce::FontOptions (13.0f));
        g.drawText (p.info, 150, 10, getWidth() - 166, 28, juce::Justification::right);
        g.setColour (panel);
        g.fillRoundedRectangle (wave.toFloat(), 10);
        g.fillRoundedRectangle (10, getHeight() - 140.0f, getWidth() - 20.0f, 132, 10);
        int n = p.vocal.getNumSamples();
        if (n == 0) { g.setColour (ink.withAlpha (0.5f)); g.drawText ("Turn Capture on and press Play in Cubase (or drag a file here)", wave, juce::Justification::centred); return; }
        juce::Graphics::ScopedSaveState save (g); g.reduceClipRegion (wave);
        for (auto r : p.regions) stroke (g, span (r.start, r.end), fxColour (r.fx));
        if (p.loop && p.loopB > p.loopA) { g.setColour (juce::Colours::yellow); g.drawRect (span (p.loopA, p.loopB), 2); }
        if (selB > selA) { g.setColour (juce::Colours::white.withAlpha (0.2f)); g.fillRect (span (selA, selB)); }
        if (dragging) stroke (g, span (juce::jmin (from, to), juce::jmax (from, to)), selectMode ? juce::Colours::white : fxColour (current));
        double perPx = visible() / wave.getWidth();
        g.setColour (accent);
        for (int x = 0; x < wave.getWidth(); ++x)
        {
            int a = juce::jlimit (0, n - 1, (int) (viewStart + x * perPx)), len = juce::jlimit (1, n - a, (int) perPx);
            bool gone = false;
            for (auto& m : p.muted) gone = gone || (a >= m.first && a < m.second);
            float h = gone ? 0 : juce::jmin (1.0f, p.vocal.getMagnitude (a, len)) * wave.getHeight() * 0.46f;
            g.drawVerticalLine (wave.getX() + x, wave.getCentreY() - h, wave.getCentreY() + h + 1);
        }
        g.setColour (juce::Colours::orange);
        for (int c : p.cuts) g.fillRect (span (c, c).withWidth (2));
        g.setColour (juce::Colours::white); g.fillRect (span (p.pos, p.pos).withWidth (2));
    }

    void resized() override
    {
        int w = getWidth(), h = getHeight(), bw = (w - 20) / 12, i = 0;
        for (auto* b : tools()) b->setBounds (10 + bw * i++, 44, bw - 4, 30);
        wave = { 10, 82, w - 20, h - 82 - 194 };
        bar.setBounds (10, wave.getBottom() + 3, w - 20, 10);
        for (int f = 0; f < 7; ++f) fxB[f].setBounds (10 + f * (w - 20) / 7, h - 176, (w - 20) / 7 - 4, 30);
        int x = 16, kw = (w - 32) / 9;
        for (int k = 0; k < 9; ++k)
            if (k == 8 || ((masks[current] >> k) & 1))
            {
                int at = k == 8 ? w - 16 - kw : x;
                labels[k].setBounds (at, h - 138, kw, 18); knobs[k].setBounds (at, h - 120, kw, 108); x += kw;
            }
    }

    // bristly brush stroke across the waveform
    static void stroke (juce::Graphics& g, juce::Rectangle<int> r, juce::Colour col)
    {
        juce::Random rnd (7);
        for (int y = r.getY() + 8; y < r.getBottom() - 8; y += 5)
        {
            float x1 = r.getX() + rnd.nextFloat() * 10 - 5, x2 = r.getRight() + rnd.nextFloat() * 10 - 5;
            g.setColour (col.withAlpha (0.22f + rnd.nextFloat() * 0.2f));
            g.drawLine (x1, (float) y, juce::jmax (x1 + 2, x2), y + rnd.nextFloat() * 4 - 2, 7.0f);
        }
    }
    juce::MouseCursor getMouseCursor() override
    {
        if (selectMode || ! wave.contains (getMouseXYRelative())) return juce::MouseCursor::NormalCursor;
        juce::Image img (juce::Image::ARGB, 32, 32, true);
        juce::Graphics g (img);
        g.setColour (juce::Colour (0xffc98a4b)); g.drawLine (15, 17, 29, 3, 5.0f);   // handle
        g.setColour (juce::Colours::silver); g.drawLine (11, 21, 16, 16, 8.0f);      // ferrule
        juce::Path tip; tip.startNewSubPath (2, 30); tip.quadraticTo (3, 19, 9, 17);
        tip.lineTo (15, 23); tip.quadraticTo (11, 31, 2, 30);
        g.setColour (fxColour (current)); g.fillPath (tip);
        g.setColour (juce::Colours::black); g.strokePath (tip, juce::PathStrokeType (1.0f));
        return juce::MouseCursor (img, 2, 30);
    }
    void mouseMove (const juce::MouseEvent&) override { updateMouseCursor(); }
    void mouseDown (const juce::MouseEvent& e) override
    {
        if (! wave.contains (e.getPosition()) || p.vocal.getNumSamples() == 0) return;
        from = to = sampleAt (e.x);
        if (e.mods.isPopupMenu())
        {
            p.push(); auto& r = p.regions;
            r.erase (std::remove_if (r.begin(), r.end(), [this] (Region g) { return from >= g.start && from < g.end; }), r.end());
            p.dirty = true;
        }
        else dragging = true;
    }
    void mouseDrag (const juce::MouseEvent& e) override { if (dragging) to = sampleAt (e.x); }
    void mouseUp (const juce::MouseEvent& e) override
    {
        if (! dragging) return;
        dragging = false;
        int a = juce::jmin (from, to), b = juce::jmax (from, to);
        if (std::abs (e.getDistanceFromDragStartX()) < 4) // click: move playhead
        {
            p.pos = from; selA = selB = 0;
            if (p.loop) // loop the painted section under the click, including its tail
                for (auto r : p.regions)
                    if (from >= r.start && from < r.end)
                    {
                        int pre = r.fx == BackVerb ? (int) (2.3 * p.sr) : 0, post = r.fx == Throw ? (int) (1.5 * p.sr) : 0;
                        p.loopA = juce::jmax (0, r.start - pre); p.loopB = r.end + post; p.pos = p.loopA.load();
                    }
            if (selectMode && ! p.cuts.empty()) // and pick the slice clicked on
            {
                selB = p.vocal.getNumSamples();
                for (int c : p.cuts) { if (c <= from) selA = juce::jmax (selA, c); else selB = juce::jmin (selB, c); }
            }
        }
        else if (selectMode) { selA = a; selB = b; }
        else { p.push(); p.regions.push_back ({ a, b, current }); p.dirty = true; }
    }
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& d) override
    {
        if (e.mods.isShiftDown()) viewStart -= (d.deltaY + d.deltaX) * visible() * 0.3;
        else setZoom (zoom * (d.deltaY > 0 ? 1.25 : 0.8));
    }

private:
    std::array<juce::TextButton*, 12> tools() { return { &captureB, &loopB, &loadB, &playB, &paintB, &selectB, &sliceB, &deleteB, &undoB, &outB, &inB, &exportB }; }
    void open (const juce::File& f) { p.load (f); zoom = 1; viewStart = 0; selA = selB = 0; }
    void slice()
    {
        if (p.vocal.getNumSamples() == 0) return;
        p.push();
        if (selB > selA) { p.cuts.push_back (selA); p.cuts.push_back (selB); }
        else p.cuts.push_back (p.pos);
    }
    void select (int f)
    {
        current = f;
        for (int i = 0; i < 7; ++i) fxB[i].setToggleState (i == f, juce::dontSendNotification);
        for (int k = 0; k < 8; ++k)
        {
            attach[k].reset(); knobs[k].onValueChange = nullptr;
            bool used = (masks[f] >> k) & 1;
            knobs[k].setVisible (used); labels[k].setVisible (used);
            attach[k] = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.state, paramId (f, k), knobs[k]);
            knobs[k].onValueChange = [this] { p.dirty = true; };
        }
        resized();
    }
    int startAt() const { return p.first < p.last ? p.first : 0; }
    int endAt() const { return p.first < p.last ? p.last : p.vocal.getNumSamples(); }
    double visible() const { return juce::jmax (1.0, (endAt() - startAt()) / zoom); }
    void setZoom (double z)
    {
        double centre = viewStart + visible() / 2;
        zoom = juce::jlimit (1.0, 200.0, z);
        viewStart = centre - visible() / 2;
    }
    void scrollBarMoved (juce::ScrollBar*, double start) override { viewStart = start; }
    void timerCallback() override
    {
        if (p.dirty && ! juce::ModifierKeys::currentModifiers.isAnyMouseButtonDown()) p.render();
        int at = p.pos;
        if (p.playing && (at < viewStart || at > viewStart + visible())) viewStart = at;
        double a = startAt(), z = endAt();
        viewStart = juce::jlimit (a, juce::jmax (a, z - visible()), viewStart);
        bar.setRangeLimits (a, juce::jmax (a + 1.0, z), juce::dontSendNotification);
        bar.setCurrentRange (viewStart, visible(), juce::dontSendNotification);
        playB.setButtonText (p.playing ? "Stop" : "Play");
        captureB.setToggleState (p.capture, juce::dontSendNotification);
        loopB.setToggleState (p.loop, juce::dontSendNotification);
        paintB.setToggleState (! selectMode, juce::dontSendNotification);
        selectB.setToggleState (selectMode, juce::dontSendNotification);
        repaint();
    }
    int sampleAt (int x) const
    {
        double s = viewStart + (x - wave.getX()) * visible() / wave.getWidth();
        return (int) juce::jlimit ((double) startAt(), (double) endAt(), s);
    }
    juce::Rectangle<int> span (int a, int b) const
    {
        double s = wave.getWidth() / visible();
        return { wave.getX() + (int) ((a - viewStart) * s), wave.getY(), (int) ((b - a) * s), wave.getHeight() };
    }
    template <typename Fn> void choose (int mode, Fn fn)
    {
        chooser = std::make_unique<juce::FileChooser> ("QVoxFX", juce::File(), "*.wav;*.aif;*.aiff;*.flac");
        chooser->launchAsync (mode | juce::FileBrowserComponent::canSelectFiles,
                              [fn] (const juce::FileChooser& c) { if (c.getResult() != juce::File()) fn (c.getResult()); });
    }

    Look look;
    Processor& p;
    juce::TextButton loadB { "Load" }, playB { "Play" }, paintB { "Paint FX" }, selectB { "Select" }, sliceB { "Slice" },
                     deleteB { "Delete" }, captureB { "Capture" }, loopB { "Loop" }, undoB { "Undo" }, outB { "Zoom -" }, inB { "Zoom +" }, exportB { "Export" }, fxB[7];
    juce::Slider knobs[9]; juce::Label labels[9];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attach[8], output;
    juce::ScrollBar bar { false };
    std::unique_ptr<juce::FileChooser> chooser;
    juce::Rectangle<int> wave;
    int current = 0, from = 0, to = 0, selA = 0, selB = 0;
    double zoom = 1, viewStart = 0;
    bool dragging = false, selectMode = false;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
