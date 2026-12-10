% Configure a continuous radial-motion experiment.
% The scenario compiler validates waypoints before generating synchronized IQ.
clearvars; clc;
modesToRun = 2;                                                      % 1 = 15.36 MS/s; 2 = 30.72 MS/s.
modeFs = [15.36e6, 30.72e6];
modeBandwidthMHz = [10, 20];
modePRB = [24, 51];
fc = 3604.8e6;                                                       % Physical RF frequency in Hz.
scsKHz = 30;
numSubframes = 200;                                                  % Period of reusable NR source, in milliseconds.
NCellID = 0;
outputFormat = 'sc16';                                               % Select 'sc16' or 'fc32' for both channels.
preRoll_s = 0;                                                       % Observation time before the scenario clock starts.
postRoll_s = 0;                                                      % Observation time after the last finite scenario.
stationaryOnlyDuration_s = [];                                       % Optional duration if no finite motion or wait exists.
chunk_s = 0.020;                                                     % Process one CPI-sized block at a time.
DopplerSign = 1;                                                     % +1 matches legacy generator; -1 is physical receding-negative convention.
EnableDirectLeakage = true;
DirectLeakagePower_dB = -20;
EnableNoise = true;
NoisePowerRelative_dB = -60;
refPeak = 0.7;
showPlots = true;
c = 299792458;

overwriteOutput = true;                                              % Replace existing IQ recordings.

% Define independent radial trajectories as [range, velocity].
% The compiler derives constant acceleration and arrival time; positive velocity increases range.

%          Range(m)   Velocity(m/s)
Target(1) = struct('Scenario',[
     20     0
     60    40
     80   -20
     40     0
    ], ...
    'Power_dB',-30,'Enabled',true,'StartTime_s',0, ...
    'EndBehavior','hold','InitialPhase_rad',0);

Target(2) = struct('Scenario',[
      0    40
    200     0
      0   -40
    ], ...
    'Power_dB',-40,'Enabled',true,'StartTime_s',0, ...
    'EndBehavior','disappear','InitialPhase_rad',0);

Target(3) = struct('Scenario',[
    400   -30
      0   -30
    ], ...
    'Power_dB',-45,'Enabled',true,'StartTime_s',0, ...
    'EndBehavior','disappear','InitialPhase_rad',0);

% Validate the entire experiment before creating any large files.
% Compiled segment times are shared by the echo engine and truth exporter.
assert(all(ismember(modesToRun,[1 2])) && numel(unique(modesToRun))==numel(modesToRun));
assert(isscalar(preRoll_s) && isfinite(preRoll_s) && preRoll_s>=0);
assert(isscalar(postRoll_s) && isfinite(postRoll_s) && postRoll_s>=0);
assert(isempty(stationaryOnlyDuration_s) || (isscalar(stationaryOnlyDuration_s) && ...
    isfinite(stationaryOnlyDuration_s) && stationaryOnlyDuration_s>0));
assert(chunk_s>0 && isfinite(chunk_s));
assert(ismember(DopplerSign,[-1 1]));
assert(any(strcmp(outputFormat,{'sc16','fc32'})), 'Unsupported IQ format.');
bytesPerSample = 8 - 4*strcmp(outputFormat,'sc16');                  % Complex SC16 uses four bytes; FC32 uses eight.
rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir), rootDir=pwd; end
outDir=fullfile(rootDir,'data','moving_targets');
if ~isfolder(outDir), mkdir(outDir); end
% Compile each enabled trajectory and derive the recording horizon.
% Waiting times are explicit only for stationary intervals, whose duration is not inferable.
scenarioEnd_s=0;
hasFiniteScenario=false;
for k=1:numel(Target)
    if ~Target(k).Enabled, continue; end
    if ~isfield(Target,'WaitTime_s') || isempty(Target(k).WaitTime_s)
        Target(k).WaitTime_s=zeros(max(0,size(Target(k).Scenario,1)-1),1);
    end
    [times,acceleration]=compileScenario(Target(k));
    Target(k).Times_s=times;
    Target(k).Acceleration_mps2=acceleration;
    if Target(k).Times_s(end)>0
        scenarioEnd_s=max(scenarioEnd_s,Target(k).StartTime_s+Target(k).Times_s(end));
        hasFiniteScenario=true;
    end
end
assert(any([Target.Enabled]),'Enable at least one target.');
if ~hasFiniteScenario
    assert(~isempty(stationaryOnlyDuration_s), ...
        'No finite scenario: specify a stationary waiting segment or stationaryOnlyDuration_s.');
    scenarioEnd_s=stationaryOnlyDuration_s;
end
requestedDuration_s=preRoll_s+scenarioEnd_s+postRoll_s;
nCPI=ceil(requestedDuration_s/0.020-8*eps(requestedDuration_s/0.020));
nCPI=max(1,nCPI);
duration_s=nCPI*0.020;                                               % Round upward to a complete CPI.
for k=1:numel(Target)
    if ~Target(k).Enabled, continue; end
    Target(k).StartTime_s=Target(k).StartTime_s+preRoll_s;
    assert(Target(k).StartTime_s<duration_s,'Enabled target %d starts outside the recording.',k);
    q=Target(k);
    if strcmp(q.EndBehavior,'continue')
        remaining=max(0,duration_s-q.StartTime_s-q.Times_s(end));
        assert(q.Scenario(end,1)+q.Scenario(end,2)*remaining>=0, ...
        'Target %d continued trajectory reaches negative range.',k);
    end
    fprintf('Target %d: waypoint times (recording seconds): %s\n', ...
        k,mat2str((q.StartTime_s+q.Times_s).',6));
    disp(table(q.StartTime_s+q.Times_s,q.Scenario(:,1),q.Scenario(:,2), ...
        q.Acceleration_mps2,'VariableNames',{'Time_s','Range_m','Velocity_mps','Acceleration_mps2'}));
end
fprintf('Scenario duration %.6f s; recording %.6f s (%d CPI intervals).\n', ...
    scenarioEnd_s,duration_s,nCPI);
for modeIdx=modesToRun
    fprintf('Mode %d: %.3f GB for both %s files.\n',modeIdx, ...
        2*bytesPerSample*round(duration_s*modeFs(modeIdx))/1e9,outputFormat);
end
truthTime=((0:nCPI-1).'+0.5)*0.020;                                  % CPI midpoint timestamps.
truth=table();
for k=1:numel(Target)
    if ~Target(k).Enabled, continue; end
    [r,v,a,active]=targetState(Target(k),truthTime);
    truth=[truth; table(truthTime,repmat(k,size(r)),r,v,a,DopplerSign*2*fc*v/c, ...
        repmat(Target(k).Power_dB,size(r)),active,'VariableNames', ...
        {'Time_s','TargetID','Range_m','Velocity_mps','Acceleration_mps2','Doppler_Hz','Power_dB','Active'})]; %#ok<AGROW>
end
truthFile=fullfile(outDir,'moving_target_truth.csv');
% Check every requested output before writing data or replacing ground truth.
for modeIdx=modesToRun
    fftSize=round(modeFs(modeIdx)/(scsKHz*1e3));
    if ~overwriteOutput
        assert(~isfile(fullfile(outDir,sprintf('ch0_nr_reference_%dms_%d.%s',round(duration_s*1000),fftSize,outputFormat))) && ...
               ~isfile(fullfile(outDir,sprintf('ch1_nr_moving_echo_%dms_%d.%s',round(duration_s*1000),fftSize,outputFormat))), ...
               'Output exists. Move or delete the previous pair before regenerating.');
    end
end
if showPlots
    figure('Name','Moving target scenarios');
    fields={'Range_m','Velocity_mps','Acceleration_mps2','Doppler_Hz'};
    labels={'Range (m)','Radial velocity (m/s)','Acceleration (m/s^2)','Doppler (Hz)'};
    for j=1:4
        subplot(4,1,j); hold on; grid on;
        for k=1:numel(Target)
            rows=truth.TargetID==k & truth.Active;
            values=truth.(fields{j});
            plot(truth.Time_s(rows),values(rows),'DisplayName',sprintf('Target %d',k));
        end
        ylabel(labels{j}); if j==1, legend show; end
    end
    xlabel('Time (s)');
end

% Build the NR carrier and TDD downlink waveform.
% The waveform forms the common source for both reference and simulated echoes.
for modeIdx = modesToRun                                             % Iterate over each waveform mode.
    Fs = modeFs(modeIdx);                                            % Sampling frequency in samples per second.
    channelBWMHz = modeBandwidthMHz(modeIdx);                        % Nominal channel bandwidth in MHz.
    numPRB = modePRB(modeIdx);                                       % Number of allocated resource blocks.
    Nfft = round(Fs/(scsKHz*1e3));                                   % Useful OFDM symbol length in samples.
    assert(abs(Fs-Nfft*scsKHz*1e3)<1 && numPRB*12<=Nfft, ...         % Reject incompatible inputs or dimensions.
        'Invalid sampling rate, SCS, FFT size, or PRB combination.');
    rng(2026);                                                       % Reset the random seed for repeatable simulation.

    fprintf('\n=== Mode %d: %.2f MS/s | %d MHz BW | %d PRBs | Nfft=%d ===\n', ...
        modeIdx,Fs/1e6,channelBWMHz,numPRB,Nfft);

    scsCarrier = nrSCSCarrierConfig( ...
        'SubcarrierSpacing',scsKHz,'NStartGrid',0,'NSizeGrid',numPRB);
    bwp = nrWavegenBWPConfig( ...
        'BandwidthPartID',1,'SubcarrierSpacing',scsKHz, ...
        'NStartBWP',0,'NSizeBWP',numPRB);
    ssb = nrWavegenSSBurstConfig( ...
        'Enable',true,'BlockPattern','Case B', ...
        'TransmittedBlocks',[1 0 0 0],'Period',20);

    pdschFull = nrWavegenPDSCHConfig( ...
        'Enable',true,'BandwidthPartID',1, ...
        'Modulation','QPSK','NumLayers',1, ...
        'TargetCodeRate',0.5,'PRBSet',0:numPRB-1, ...
        'SlotAllocation',0:6,'Period',10, ...
        'SymbolAllocation',[0 14],'RNTI',1,'NID',0);
    pdschMixed = nrWavegenPDSCHConfig( ...
        'Enable',true,'BandwidthPartID',1, ...
        'Modulation','QPSK','NumLayers',1, ...
        'TargetCodeRate',0.5,'PRBSet',0:numPRB-1, ...
        'SlotAllocation',7,'Period',10, ...
        'SymbolAllocation',[0 6],'RNTI',1,'NID',0);

    cfg = nrDLCarrierConfig;
    cfg.FrequencyRange = 'FR1';
    cfg.ChannelBandwidth = channelBWMHz;
    cfg.NCellID = NCellID;
    cfg.NumSubframes = numSubframes;
    cfg.SampleRate = Fs;
    cfg.CarrierFrequency = 0;
    cfg.SCSCarriers = {scsCarrier};
    cfg.BandwidthParts = {bwp};
    cfg.SSBurst = ssb;
    cfg.PDSCH = {pdschFull,pdschMixed};
    if ~isempty(cfg.PDCCH)
        for k=1:numel(cfg.PDCCH), cfg.PDCCH{k}.Enable=false; end
    end
    if ~isempty(cfg.CSIRS)
        for k=1:numel(cfg.CSIRS), cfg.CSIRS{k}.Enable=false; end
    end

    fprintf('Generating %d ms NR waveform...\n',numSubframes);
    wave = nrWaveformGenerator(cfg);
    x = double(wave(:,1));                                           % Convert to double precision for numerical operations.
    clear wave;
    N = numel(x);                                                    % Count the elements of the input array.
    assert(N == round(numSubframes*1e-3*Fs),'Unexpected waveform length.');
    assert(max(abs(x)) > 0,'Generated NR waveform is empty.');
    x = x * (refPeak/max(abs(x)));                                   % Scale the waveform to the requested peak complex magnitude.

    % Stream paired recordings without allocating the full scenario in RAM.
    % Absolute sample indices keep delay, phase and TDD timing continuous across chunks.
    total=round(duration_s*Fs);
    block=max(1,round(chunk_s*Fs));
    duration_ms=round(duration_s*1000);
    refFile=fullfile(outDir,sprintf('ch0_nr_reference_%dms_%d.%s',duration_ms,Nfft,outputFormat));
    echoFile=fullfile(outDir,sprintf('ch1_nr_moving_echo_%dms_%d.%s',duration_ms,Nfft,outputFormat));
    if ~overwriteOutput
        assert(~isfile(refFile) && ~isfile(echoFile), ...
            'Output exists. Move or delete the previous pair before regenerating.');
    end
activeRef=abs(x)>1e-8;
    noiseAmp=sqrt(mean(abs(x(activeRef)).^2)*10^(NoisePowerRelative_dB/10)/2);
    streamScenario(refFile,echoFile,x,Target,total,block,Fs,fc,c,DopplerSign, ...
        EnableDirectLeakage,DirectLeakagePower_dB,EnableNoise,noiseAmp,outputFormat);
    fprintf('Saved %s\nSaved %s\n%d bytes per channel\n',refFile,echoFile,bytesPerSample*total);
end
writetable(truth,truthFile);                                         % Publish truth after successful IQ generation.

function [times,acceleration]=compileScenario(q)
    % Derive constant acceleration and positive duration from consecutive states.
    % The compiled trajectory supplies continuous range and phase to the echo engine.
    s=q.Scenario;                                                    % Each row contains range and signed radial velocity.
    assert(size(s,2)==2 && ~isempty(s) && all(isfinite(s(:))) && all(s(:,1)>=0), ...
    'Scenario must contain two finite columns [range_m, velocity_mps] with non-negative ranges.');
    assert(isscalar(q.StartTime_s) && isfinite(q.StartTime_s) && q.StartTime_s>=0);
    assert(isscalar(q.Power_dB) && isfinite(q.Power_dB) && isscalar(q.InitialPhase_rad) && isfinite(q.InitialPhase_rad));
    assert(any(strcmp(q.EndBehavior,{'hold','continue','disappear'})));
    if strcmp(q.EndBehavior,'hold'), assert(s(end,2)==0,'Hold requires zero final velocity.'); end
    waits=q.WaitTime_s(:);
    assert(numel(waits)==size(s,1)-1 && all(isfinite(waits)) && all(waits>=0), ...
        'WaitTime_s must contain one nonnegative value per segment.');
    times=zeros(size(s,1),1);                                        % First waypoint occurs at local time zero.
    acceleration=zeros(size(s,1),1);                                 % Final waypoint has no outgoing acceleration.
    for i=1:size(s,1)-1
        r=s(i,1); v=s(i,2); vf=s(i+1,2); dr=s(i+1,1)-r;
        if dr==0 && v==0 && vf==0
            dt=waits(i);                                             % A stationary dwell requires an explicit duration.
            assert(dt>0,'Stationary segment %d requires positive WaitTime_s.',i);
            a=0;
        else
            assert(waits(i)==0,'WaitTime_s is only for stationary segments.');
            assert(v+vf~=0, ...
                'Segment %d has zero mean velocity: add an intermediate waypoint or a stationary wait.',i);
            dt=2*dr/(v+vf);                                          % Displacement divided by mean velocity.
            assert(isfinite(dt) && dt>0, ...
                'Segment %d cannot reach its endpoint in positive time; check velocity signs and ranges.',i);
            a=(vf-v)/dt;                                            % Velocity change divided by elapsed time.
        end
        assert(isfinite(a) && abs(v*dt+0.5*a*dt^2-dr)<1e-7*max(1,abs(dr)), ...
            'Numerical inconsistency in segment %d.',i);
        if a~=0 && -v/a>0 && -v/a<dt
            assert(r-v^2/(2*a)>0,'Target crosses zero range in segment %d.',i);
        end
        acceleration(i)=a;                                          % Store the outgoing segment acceleration.
        times(i+1)=times(i)+dt;                                      % Accumulate arrival time at the next waypoint.
        assert(isfinite(times(i+1)) && times(i+1)>times(i),'Invalid cumulative waypoint time.');
    end
end

function [r,v,a,active]=targetState(q,t)
    % Evaluate a continuous piecewise quadratic range trajectory.
    % Inactive samples retain a finite placeholder state but contribute no echo.
    u=t-q.StartTime_s; s=q.Scenario; times=q.Times_s; acc=q.Acceleration_mps2;
    r=repmat(s(1,1),size(t)); v=zeros(size(t)); a=v;
    active=q.Enabled & u>=0;
    for i=1:size(s,1)-1
        mask=u>=times(i) & u<times(i+1);
        dt=u(mask)-times(i);
        r(mask)=s(i,1)+s(i,2)*dt+0.5*acc(i)*dt.^2;
        v(mask)=s(i,2)+acc(i)*dt; a(mask)=acc(i);
    end
    mask=u>=times(end);
    r(mask)=s(end,1); v(mask)=s(end,2);
    if strcmp(q.EndBehavior,'continue')
        r(mask)=s(end,1)+s(end,2)*(u(mask)-times(end));
    elseif strcmp(q.EndBehavior,'disappear')
        active(mask)=false;
    end
end

function streamScenario(refFile,echoFile,x,targets,total,block,Fs,fc,c,sgn,leak,leakDb,noise,noiseAmp,outputFormat)
    % Generate each block from the periodic NR source and absolute motion time.
    % Linear interpolation implements fractional delay; phase derives from range displacement.
    f0=fopen(refFile,'wb','ieee-le'); assert(f0>=0,'Cannot open reference file.');
    cleanup0=onCleanup(@() fclose(f0));
    f1=fopen(echoFile,'wb','ieee-le'); assert(f1>=0,'Cannot open echo file.');
    cleanup1=onCleanup(@() fclose(f1));
    N=numel(x);
    clipped=[0 0];                                                   % Count saturated I/Q components in each channel.
    for first=0:block:total-1
        n=(first:min(first+block-1,total-1)).'; t=n/Fs;
        ch0=x(mod(n,N)+1); ch1=complex(zeros(size(ch0)));
        if leak, ch1=10^(leakDb/20)*ch0; end
        for k=1:numel(targets)
            q=targets(k); if ~q.Enabled, continue; end
            [r,~,~,active]=targetState(q,t);
            pos=mod(n-2*r*Fs/c,N); lo=floor(pos); frac=pos-lo;
            delayed=(1-frac).*x(lo+1)+frac.*x(mod(lo+1,N)+1);
            phase=sgn*4*pi*fc/c*(r-q.Scenario(1,1))+q.InitialPhase_rad;
            ch1=ch1+10^(q.Power_dB/20)*active.*delayed.*exp(1j*phase);
        end
        if noise
            ch0=ch0+noiseAmp*(randn(size(ch0))+1j*randn(size(ch0)));
            ch1=ch1+noiseAmp*(randn(size(ch1))+1j*randn(size(ch1)));
        end
        clipped(1)=clipped(1)+writeBlock(f0,ch0,outputFormat);       % Write reference using the selected encoding.
        clipped(2)=clipped(2)+writeBlock(f1,ch1,outputFormat);       % Preserve the same amplitude scale in surveillance.
        if mod(first,round(Fs))==0, fprintf('Generated %.2f / %.2f s\n',first/Fs,total/Fs); end
    end
    if any(clipped), warning('SC16 saturation: CH0=%d, CH1=%d I/Q components.',clipped(1),clipped(2)); end
end

function clipped=writeBlock(fid,z,outputFormat)
    % Encode interleaved I/Q with a common scale for both channels.
    % The offline SC16 reader divides signed integers by 32768.
    z=z(:);                                                          % Use a column vector of complex samples.
    iq=reshape([real(z).';imag(z).'],[],1);                          % Interleave I and Q in sample order.
    clipped=0;
    if strcmp(outputFormat,'sc16')
        q=round(iq*32768);                                           % Quantize each real component to signed 16-bit units.
        clipped=nnz(q<-32768 | q>32767);                             % Count components outside the representable interval.
        q=int16(min(max(q,-32768),32767));                           % Saturate instead of wrapping integer overflow.
        count=fwrite(fid,q,'int16');                                 % Write signed little-endian 16-bit values.
    else
        count=fwrite(fid,single(iq),'single');                       % Write little-endian float32 components.
    end
    assert(count==2*numel(z),'Short write: check disk space.');
end
