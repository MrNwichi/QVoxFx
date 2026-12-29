#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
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
    bool replace = r.fx == Stutter || r.fx == Deep || r.fx == High || r.fx == TapeStop;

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

class Processor : public juce::AudioProcessor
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
                                                   .withOutput ("Out", juce::AudioChannelSet::stereo())) {}

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        for (int f = 0; f < 7; ++f)
            for (int k = 0; k < 8; ++k)
                l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { paramId (f, k), 1 },
                       fxNames[f] + " " + knobNames[k], 0.0f, 100.0f, defaults[k]));
        return l;
    }

    void load (const juce::File& f, bool match = true)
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
        // "read" the vocal: loudness and brightness
        double all = 0, high = 0; int count = 0; float prev = 0;
        for (int i = 0; i < res.getNumSamples(); ++i)
        {
            float x = res.getSample (0, i), diff = x - prev; prev = x;
            if (std::abs (x) > 0.01f) { all += x * x; high += diff * diff; ++count; }
        }
        float db = juce::Decibels::gainToDecibels ((float) std::sqrt (all / juce::jmax (1, count)));
        float gain = match && count > 0 ? juce::jlimit (-12.0f, 12.0f, -18.0f - db) : 0.0f;
        res.applyGain (juce::Decibels::decibelsToGain (gain));
        info = "Level matched " + String (gain, 1) + " dB";
        timelineStart = -1;
        { const juce::SpinLock::ScopedLockType sl (lock); playing = false; rendered.setSize (0, 0); }
        vocal = std::move (res); file = f; regions.clear(); render();
    }

    Buf capture;
    std::atomic<bool> capturing { false }, captureDone { false };
    std::atomic<juce::int64> timelineStart { -1 }, captureStart { -1 };
    int captureLen = 0;

    void startCapture()
    {
        const juce::SpinLock::ScopedLockType sl (lock);
        capture.setSize (2, (int) (sr * 480)); capture.clear(); // up to 8 minutes
        captureLen = 0; captureStart = -1; playing = false; captureDone = false; capturing = true;
        info = "Armed: press Play in your DAW, press Stop when done";
    }

    void finishCapture()
    {
        { const juce::SpinLock::ScopedLockType sl (lock); capturing = false; captureDone = false; }
        if (captureLen < 64) { info = "Nothing captured"; return; }
        auto dir = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory).getChildFile ("QVoxFX");
        dir.createDirectory();
        auto f = dir.getChildFile ("capture_" + juce::Uuid().toString() + ".wav");
        Buf take (capture.getArrayOfWritePointers(), 2, captureLen);
        if (! writeWav (f, take, 32)) { info = "Could not save capture"; return; }
        load (f, false);
        timelineStart = captureStart.load();
        capture.setSize (0, 0);
        info = "Captured. Paint, then play in your DAW";
    }

    void render()
    {
        dirty = false;
        int n = vocal.getNumSamples();
        if (n == 0) return;
        Buf base; base.makeCopyOf (vocal);
        Buf out (2, n + (int) (5 * sr)); out.clear();
        for (int c = 0; c < 2; ++c) out.copyFrom (c, 0, base, c, 0, n);
        for (auto r : regions)
        {
            float v[8];
            for (int k = 0; k < 8; ++k) v[k] = state.getRawParameterValue (paramId (r.fx, k))->load();
            for (int k : { Sat, Width, Air, Dark }) if (! ((masks[r.fx] >> k) & 1)) v[k] = 0;
            applyFx (base, out, sr, r, v);
        }
        const juce::SpinLock::ScopedLockType sl (lock);
        rendered = std::move (out);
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
    bool exportWav (const juce::File& f) { return writeWav (f, rendered, 24); }

    void prepareToPlay (double rate, int) override
    {
        if (rate == sr) return;
        double scale = rate / sr; sr = rate;
        if (file.existsAsFile())
        {
            auto keep = regions; auto t = timelineStart.load(); load (file, t < 0);
            if (t >= 0) timelineStart = (juce::int64) (t * scale);
            for (auto r : keep) regions.push_back ({ (int) (r.start * scale), juce::jmin (vocal.getNumSamples(), (int) (r.end * scale)), r.fx });
            render();
        }
    }
    void releaseResources() override {}
    void processBlock (Buf& b, juce::MidiBuffer&) override
    {
        juce::int64 host = -1;
        if (auto* head = getPlayHead())
            if (auto info_ = head->getPosition())
                if (info_->getIsPlaying())
                    if (auto t = info_->getTimeInSamples()) host = *t;
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked()) return;
        int num = b.getNumSamples(), chans = juce::jmin (2, b.getNumChannels());
        if (capturing)
        {
            if (host < 0) { if (captureLen > 0) captureDone = true; return; }
            if (captureDone) return;
            if (captureStart < 0) captureStart = host;
            auto off = host - captureStart.load();
            if (off < 0 || off >= capture.getNumSamples()) return;
            int n = juce::jmin (num, capture.getNumSamples() - (int) off);
            for (int c = 0; c < 2; ++c) capture.copyFrom (c, (int) off, b, juce::jmin (c, chans - 1), 0, n);
            captureLen = juce::jmax (captureLen, (int) off + n);
            return;
        }
        if (timelineStart >= 0) // locked to the DAW timeline
        {
            if (host < 0) return;
            auto p = host - timelineStart.load();
            pos = (int) juce::jlimit ((juce::int64) 0, (juce::int64) vocal.getNumSamples(), p);
            for (int i = 0; i < num; ++i)
            {
                auto j = p + i;
                if (j < 0 || j >= rendered.getNumSamples()) continue;
                for (int c = 0; c < chans; ++c)
                {
                    float x = rendered.getSample (c, (int) j);
                    if (j < vocal.getNumSamples()) b.setSample (c, i, x);
                    else b.addSample (c, i, x); // effect tails over the live track
                }
            }
            return;
        }
        if (! playing) return; // pass input through
        b.clear();
        int p = pos, n = juce::jmin (num, rendered.getNumSamples() - p);
        if (n <= 0) { playing = false; return; }
        for (int c = 0; c < chans; ++c) b.copyFrom (c, 0, rendered, c, p, n);
        pos = p + n;
    }

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        String s;
        for (auto r : regions) s << r.start << " " << r.end << " " << r.fx << ";";
        auto tree = state.copyState();
        tree.setProperty ("file", file.getFullPathName(), nullptr);
        tree.setProperty ("regions", s, nullptr);
        tree.setProperty ("rate", sr, nullptr);
        tree.setProperty ("timeline", timelineStart.load(), nullptr);
        if (auto xml = tree.createXml()) copyXmlToBinary (*xml, dest);
    }
    void setStateInformation (const void* data, int size) override
    {
        auto xml = getXmlFromBinary (data, size);
        if (xml == nullptr) return;
        state.replaceState (juce::ValueTree::fromXml (*xml));
        juce::File f (state.state["file"].toString());
        if (! f.existsAsFile()) return;
        juce::int64 t0 = state.state.getProperty ("timeline", -1);
        double scale = sr / (double) state.state.getProperty ("rate", sr);
        auto saved = state.state["regions"].toString();
        load (f, t0 < 0);
        if (t0 >= 0) timelineStart = (juce::int64) (t0 * scale);
        for (auto& item : juce::StringArray::fromTokens (saved, ";", ""))
        {
            auto t = juce::StringArray::fromTokens (item, " ", "");
            if (t.size() == 3)
                regions.push_back ({ (int) (t[0].getIntValue() * scale), juce::jmin (vocal.getNumSamples(), (int) (t[1].getIntValue() * scale)), juce::jlimit (0, 6, t[2].getIntValue()) });
        }
        render();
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

static juce::Colour fxColour (int f) { return juce::Colour::fromHSV (f / 7.0f, 0.65f, 0.95f, 1.0f); }

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    Editor (Processor& pr) : AudioProcessorEditor (pr), p (pr)
    {
        for (auto* b : { &loadB, &playB, &undoB, &exportB, &captureB }) addAndMakeVisible (b);
        for (int f = 0; f < 7; ++f)
        {
            auto& b = fxB[f]; b.setButtonText (fxNames[f]); addAndMakeVisible (b);
            b.setColour (juce::TextButton::buttonOnColourId, fxColour (f).darker());
            b.onClick = [this, f] { select (f); };
        }
        for (int k = 0; k < 8; ++k)
        {
            knobs[k].setSliderStyle (juce::Slider::RotaryVerticalDrag);
            knobs[k].setTextBoxStyle (juce::Slider::TextBoxBelow, false, 60, 18);
            labels[k].setText (knobNames[k], juce::dontSendNotification);
            labels[k].setJustificationType (juce::Justification::centred);
            addChildComponent (knobs[k]); addChildComponent (labels[k]);
        }
        loadB.onClick = [this] { choose ("Load vocal", juce::FileBrowserComponent::openMode, [this] (juce::File f) { p.load (f); }); };
        exportB.onClick = [this] { choose ("Export WAV", juce::FileBrowserComponent::saveMode, [this] (juce::File f) {
            p.info = p.exportWav (f.withFileExtension ("wav")) ? "Exported" : "Export failed"; }); };
        playB.onClick = [this] { bool was = p.playing; p.pos = 0; p.playing = ! was; };
        undoB.onClick = [this] { if (! p.regions.empty()) { p.regions.pop_back(); p.dirty = true; } };
        captureB.onClick = [this] { if (p.capturing) p.finishCapture(); else p.startCapture(); };
        setSize (860, 390); select (0); startTimerHz (20);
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

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff17181d));
        g.setColour (juce::Colour (0xff23252d)); g.fillRect (wave);
        int n = p.vocal.getNumSamples();
        if (n > 0)
        {
            for (auto r : p.regions) { g.setColour (fxColour (r.fx).withAlpha (0.35f)); g.fillRect (span (r.start, r.end)); }
            if (dragging) { g.setColour (fxColour (current).withAlpha (0.5f)); g.fillRect (span (juce::jmin (from, to), juce::jmax (from, to))); }
            g.setColour (juce::Colours::white);
            for (int x = 0; x < wave.getWidth(); ++x)
            {
                int a = (int) ((juce::int64) x * n / wave.getWidth()), len = juce::jmax (1, n / wave.getWidth());
                float m = p.vocal.getMagnitude (0, a, juce::jmin (len, n - a)) * wave.getHeight() * 0.5f;
                g.drawVerticalLine (wave.getX() + x, wave.getCentreY() - m, wave.getCentreY() + m + 1);
            }
            if (p.playing || p.timelineStart >= 0) g.fillRect (span (p.pos, p.pos).withWidth (2));
        }
        g.setColour (juce::Colours::lightgrey);
        g.drawText (p.info + "   |   drag to paint " + fxNames[current] + ", right-click removes", 10, 200, 840, 20, juce::Justification::left);
    }

    void resized() override
    {
        auto top = juce::Rectangle<int> (10, 8, 840, 28);
        for (auto* b : { &captureB, &loadB, &playB, &undoB, &exportB }) b->setBounds (top.removeFromLeft (100).reduced (3, 0));
        wave = { 10, 44, 840, 150 };
        for (int f = 0; f < 7; ++f) fxB[f].setBounds (10 + f * 120, 226, 116, 30);
        int x = 10;
        for (int k = 0; k < 8; ++k)
            if ((masks[current] >> k) & 1)
            {
                labels[k].setBounds (x, 266, 105, 18); knobs[k].setBounds (x, 284, 105, 95); x += 105;
            }
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (! wave.contains (e.getPosition()) || p.vocal.getNumSamples() == 0) return;
        from = to = sampleAt (e.x);
        if (e.mods.isPopupMenu())
        {
            auto& r = p.regions;
            r.erase (std::remove_if (r.begin(), r.end(), [this] (Region g) { return from >= g.start && from < g.end; }), r.end());
            p.dirty = true;
        }
        else dragging = true;
    }
    void mouseDrag (const juce::MouseEvent& e) override { if (dragging) to = sampleAt (e.x); }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragging && std::abs (to - from) > 64) { p.regions.push_back ({ juce::jmin (from, to), juce::jmax (from, to), current }); p.dirty = true; }
        dragging = false;
    }

private:
    void timerCallback() override
    {
        if (p.captureDone) p.finishCapture();
        captureB.setButtonText (p.capturing ? "Stop capture" : "Capture track");
        if (p.dirty && ! juce::ModifierKeys::currentModifiers.isAnyMouseButtonDown()) p.render();
        repaint();
    }
    int sampleAt (int x) { return (int) (juce::jlimit (0.0, 1.0, (x - wave.getX()) / (double) wave.getWidth()) * p.vocal.getNumSamples()); }
    juce::Rectangle<int> span (int a, int b)
    {
        double s = wave.getWidth() / (double) p.vocal.getNumSamples();
        int x1 = wave.getX() + (int) (juce::jmin (a, p.vocal.getNumSamples()) * s);
        return { x1, wave.getY(), (int) ((b - a) * s), wave.getHeight() };
    }
    template <typename Fn> void choose (const String& title, int mode, Fn fn)
    {
        chooser = std::make_unique<juce::FileChooser> (title, juce::File(), "*.wav;*.aif;*.aiff;*.flac");
        chooser->launchAsync (mode | juce::FileBrowserComponent::canSelectFiles,
                              [fn] (const juce::FileChooser& c) { if (c.getResult() != juce::File()) fn (c.getResult()); });
    }

    Processor& p;
    juce::TextButton loadB { "Load vocal" }, playB { "Play / Stop" }, undoB { "Undo paint" }, exportB { "Export" }, captureB { "Capture track" }, fxB[7];
    juce::Slider knobs[8]; juce::Label labels[8];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attach[8];
    std::unique_ptr<juce::FileChooser> chooser;
    juce::Rectangle<int> wave;
    int current = 0, from = 0, to = 0;
    bool dragging = false;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
