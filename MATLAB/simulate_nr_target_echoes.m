% Define the baseband waveform and simulated scene.
% The receiver reads the paired reference and surveillance recordings generated here.
clearvars; clc;                                                      % Reset workspace variables and command output.

modesToRun = [1 2];                                                  % Select both waveform modes; use one index for a single mode.
modeFs = [15.36e6, 30.72e6];                                         % Sampling frequency in samples per second.
modeBandwidthMHz = [10, 20];                                         % Nominal channel bandwidth in MHz.
modePRB = [24, 51];                                                  % Number of allocated resource blocks.

fc = 3604.8e6;                                                       % Set the physical RF carrier in Hz for target Doppler conversion.
scsKHz = 30;                                                         % Subcarrier spacing in kilohertz.
numSubframes = 200;                                                  % Duration in 1 ms NR subframes.
NCellID = 0;                                                         % NR physical cell identity.

Target(1) = struct('Range_m',100, 'Speed_mps', 21, 'Power_dB',-30, 'Enabled',true);      % Define a target range, radial speed, relative power and enable flag.
Target(2) = struct('Range_m',200, 'Speed_mps',  -13, 'Power_dB',-60, 'Enabled',true);    % Define a target range, radial speed, relative power and enable flag.
Target(3) = struct('Range_m',350, 'Speed_mps',0, 'Power_dB',-40, 'Enabled',true);        % Define a target range, radial speed, relative power and enable flag.
Target(4) = struct('Range_m',300,  'Speed_mps',  17, 'Power_dB',-40, 'Enabled',true);    % Define a target range, radial speed, relative power and enable flag.
Target(5) = struct('Range_m',300,  'Speed_mps',  0, 'Power_dB',-50, 'Enabled',true);     % Define a target range, radial speed, relative power and enable flag.
Target(6) = struct('Range_m',300,  'Speed_mps',  -17, 'Power_dB',-60, 'Enabled',true);   % Define a target range, radial speed, relative power and enable flag.

EnableDirectLeakage = true;                                          % Enable the zero-delay leakage component.
DirectLeakagePower_dB = -20;                                         % Direct leakage power relative to reference, in dB.
EnableNoise = true;                                                  % Enable independent complex Gaussian channel noise.
NoisePowerRelative_dB = -60;                                         % Noise power relative to active reference power, in dB.
refPeak = 0.7;                                                       % Reference peak complex magnitude before noise.
showPlots = true;                                                    % Enable one time-domain preview for each generated mode.
c = 299792458;                                                       % Set the speed of light in metres per second.

rootDir = fileparts(mfilename('fullpath'));                          % Project directory resolved from the script path.
if isempty(rootDir), rootDir = pwd; end                              % Use the current folder if the script path is unavailable.
dataDir = fullfile(rootDir,'data');                                  % Directory containing the project inputs.
if ~isfolder(dataDir), mkdir(dataDir); end
assert(all(ismember(modesToRun,[1 2])) && numel(unique(modesToRun))==numel(modesToRun), ...                  % Reject incompatible inputs or dimensions.
    'modesToRun must contain unique elements from [1 2].');
assert(numSubframes > 0 && mod(numSubframes,5)==0, ...               % Reject incompatible inputs or dimensions.
    'numSubframes must be a positive multiple of 5 for the 5-ms TDD pattern.');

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

    % Synthesize direct leakage and moving or stationary target copies.
    % Delay and Doppler are derived from monostatic-equivalent scene parameters.
    ch0 = x;                                                         % Use the generated NR waveform as the reference channel.
    ch1 = complex(zeros(N,1));                                       % Initialize the surveillance channel to complex zero.
    if EnableDirectLeakage
        ch1 = 10^(DirectLeakagePower_dB/20)*ch0;                     % Add a zero-delay copy with the configured relative amplitude.
    end
    n = (0:N-1).';
    t = n/Fs;
    xExt = [x;x(1)];                                                 % Append the first sample to support interpolation across periodic wrap.

    fprintf('Target | Range (m) | Speed (m/s) | Delay (samples) | Doppler (Hz) | Relative power (dB)\n');
    for k = 1:numel(Target)
        q = Target(k);
        if ~q.Enabled, continue; end                                 % Skip this item when the stated condition holds.
        assert(isfinite(q.Range_m) && q.Range_m>0 && ...             % Reject incompatible inputs or dimensions.
            isfinite(q.Speed_mps) && isfinite(q.Power_dB), ...
            'Invalid target parameters for target %d.',k);
        delaySamples = (2*q.Range_m/c)*Fs;                           % Fractional propagation delay in samples.
        fdHz = 2*q.Speed_mps*fc/c;                                   % Monostatic-equivalent Doppler frequency in Hz.
        sourcePositions = mod(n-delaySamples,N)+1;                   % Wrap delayed coordinates to the periodic waveform.
        delayed = interp1((1:N+1).',xExt,sourcePositions,'linear');  % Interpolate the delayed reference samples.
        echoAmp = 10^(q.Power_dB/20);                                % Convert relative power dB to complex amplitude ratio.
        ch1 = ch1 + echoAmp*delayed .* exp(1j*2*pi*fdHz*t);          % Accumulate the delayed copy with its time-varying Doppler phase.
        fprintf('%6d | %9.1f | %11.1f | %15.3f | %+12.2f | %+19.1f\n', ...
            k,q.Range_m,q.Speed_mps,delaySamples,fdHz,q.Power_dB);
    end
    clear xExt n t sourcePositions delayed;

    % Add independent complex noise to both channels.
    % Noise power is referenced to active reference samples before storage.
    if EnableNoise
        active = abs(ch0)>1e-8;
        assert(any(active),'No active CH0 samples for noise normalization.');
        refActivePower = mean(abs(ch0(active)).^2);                  % Average reference power over active samples.
        noisePower = refActivePower*10^(NoisePowerRelative_dB/10);   % Variance of the complex Gaussian noise.
        noiseAmp = sqrt(noisePower/2);                               % Standard deviation of each real noise component.
        ch0 = ch0 + noiseAmp*(randn(N,1)+1j*randn(N,1));             % Add independent circular complex Gaussian noise to the reference.
        ch1 = ch1 + noiseAmp*(randn(N,1)+1j*randn(N,1));             % Add independent circular complex Gaussian noise to surveillance.
        fprintf('Independent noise: %.1f dB versus active CH0 power.\n', ...
            NoisePowerRelative_dB);
    else
        fprintf('Noise disabled.\n');
    end

    ch0 = single(ch0);                                               % Convert to single precision for storage.
    ch1 = single(ch1);                                               % Convert to single precision for storage.

    % Export synchronized reference and echo FC32 files.
    % The receiver chooses the pair using duration and FFT-size suffixes.
    refFile = fullfile(dataDir,sprintf('ch0_nr_reference_%dms_%d.fc32', ...              % Construct the reference FC32 name from duration and FFT size.
        numSubframes,Nfft));
    echoFile = fullfile(dataDir,sprintf('ch1_nr_multitarget_echo_%dms_%d.fc32', ...      % Construct the echo FC32 name using the matching suffix.
        numSubframes,Nfft));
    writeFC32(refFile,ch0);
    writeFC32(echoFile,ch1);
    fprintf('Saved: %s\n       %s\n',refFile,echoFile);
    fprintf('%d complex samples/channel | %.1f ms | %.2f MS/s | %d bytes/file\n', ...
        N,1000*N/Fs,Fs/1e6,8*N);
    fprintf('CH0 peak = %.4g, CH1 peak = %.4g\n', ...
        max(abs(ch0)),max(abs(ch1)));

    % Preview the generated channel magnitudes.
    % The preview checks the waveform timing without changing stored IQ.
    if showPlots
        nShow = min(N,round(0.020*Fs));
        tShowMs = (0:nShow-1)'/Fs*1e3;
        figure('Name',sprintf('5G NR echoes | %d MHz | %d FFT', ...
            channelBWMHz,Nfft));
        subplot(2,1,1);
        plot(tShowMs,abs(ch0(1:nShow))); grid on;
        ylabel('|CH0|');
        title(sprintf('Reference: %.2f MS/s, %d MHz, %d PRBs', ...
            Fs/1e6,channelBWMHz,numPRB));
        subplot(2,1,2);
        plot(tShowMs,abs(ch1(1:nShow))); grid on;
        ylabel('|CH1|'); xlabel('Time (ms)');
        title('Delayed/Doppler target echoes');
    end
    clear x ch0 ch1;
end

fprintf('\nAll selected NR modes generated.\n');

function writeFC32(filename,z)
    z = single(z(:));                                                % Convert to single precision for storage.
    fid = fopen(filename,'wb','ieee-le');                            % Open the file using the requested access and byte order.
    assert(fid>=0,'Cannot write file: %s',filename);                 % Reject incompatible inputs or dimensions.
    cleaner = onCleanup(@() fclose(fid));                            % Keep files closed when the cleanup object is released.
    iq = reshape([real(z).';imag(z).'],[],1);                        % Interleave the real and imaginary sample components for FC32 output.
    nWritten = fwrite(fid,iq,'single');                              % Write binary values and return the number written.
    assert(nWritten==2*numel(z),'Incomplete write: %s',filename);    % Reject incompatible inputs or dimensions.
end
