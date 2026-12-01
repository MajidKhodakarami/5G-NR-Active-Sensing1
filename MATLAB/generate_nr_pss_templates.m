% Prepare normalized time-domain NR PSS references.
% The acquisition and tracking stages use these six FC32 files as matched filters.

clearvars; clc;                                                      % Reset workspace variables and command output.
rootDir = fileparts(mfilename('fullpath'));                          % Project directory resolved from the script path.
if isempty(rootDir), rootDir = pwd; end                              % Use the current folder if the script path is unavailable.
dataDir = fullfile(rootDir,'data');                                  % Directory containing the project inputs.
if ~isfolder(dataDir), mkdir(dataDir); end

sampleRates     = [15.36e6, 30.72e6];                                % Sampling frequency in samples per second.
channelBWMHz    = [10, 20];                                          % Nominal channel bandwidth in MHz.
carrierPRBs     = [24, 51];                                          % Number of allocated resource blocks.
scsKHz         = 30;                                                 % Subcarrier spacing in kilohertz.
assert(numel(sampleRates)==numel(channelBWMHz) && ...                % Reject incompatible inputs or dimensions.
       numel(sampleRates)==numel(carrierPRBs), ...
       'The sample-rate, bandwidth and PRB lists must match.');

% Create an NR carrier for each supported sample rate.
% The waveform generator produces SSB samples using the matching FFT geometry.
for rateIdx = 1:numel(sampleRates)                                   % Iterate over each sample-rate mode.
    Fs = sampleRates(rateIdx);                                       % Sampling frequency in samples per second.
    bwMHz = channelBWMHz(rateIdx);                                   % Nominal channel bandwidth in MHz.
    numPRB = carrierPRBs(rateIdx);                                   % Number of allocated resource blocks.
    Nfft = round(Fs/(scsKHz*1e3));                                   % Useful OFDM symbol length in samples.
    assert(abs(Fs - Nfft*scsKHz*1e3) < 1, ...                        % Reject incompatible inputs or dimensions.
        'Sample rate must be an integer multiple of the SCS.');
    assert(ismember(Nfft,[512 1024]), 'Unexpected FFT size %d.', Nfft);                  % Reject incompatible inputs or dimensions.
    assert(numPRB*12 <= Nfft, ...                                    % Reject incompatible inputs or dimensions.
        'Carrier resource grid exceeds the configured FFT size.');

    scsCarrier = nrSCSCarrierConfig( ...
        'SubcarrierSpacing',scsKHz,'NStartGrid',0,'NSizeGrid',numPRB);
    bwp = nrWavegenBWPConfig( ...
        'BandwidthPartID',1,'SubcarrierSpacing',scsKHz, ...
        'NStartBWP',0,'NSizeBWP',numPRB);
    ssb = nrWavegenSSBurstConfig( ...
        'Enable',true,'BlockPattern','Case B', ...
        'TransmittedBlocks',[1 0 0 0],'Period',20);

    cfg = nrDLCarrierConfig;
    cfg.FrequencyRange = 'FR1';
    cfg.ChannelBandwidth = bwMHz;
    cfg.NumSubframes = 20;
    cfg.SampleRate = Fs;
    cfg.CarrierFrequency = 0;
    cfg.SCSCarriers = {scsCarrier};
    cfg.BandwidthParts = {bwp};
    cfg.SSBurst = ssb;
    cfg.PDSCH = {};
    cfg.PDCCH = {};
    cfg.CSIRS = {};

    fprintf('\n=== Fs = %.2f MS/s | BW = %d MHz | PRBs = %d | SCS = %d kHz | Nfft = %d ===\n', ...
        Fs/1e6, bwMHz, numPRB, scsKHz, Nfft);

    % Generate and normalize each PSS identity.
    % The extracted CP-onset window must match the receiver template convention.
    for id2 = 0:2                                                    % Iterate over each PSS identity.
        cfg.NCellID = id2;
        ssbWave = nrWaveformGenerator(cfg);                          % Generate the SSB waveform using the configured NR cell identity.
        ssbWave = ssbWave(:,1);                                      % Select the first generated complex waveform column.

        thr = 1e-8*max(abs(ssbWave));                                % Define a small relative threshold to locate the first active sample.
        firstNonzero = find(abs(ssbWave)>thr,1,'first');             % Find the start of the nonzero PSS waveform.
        assert(~isempty(firstNonzero), ...                           % Reject incompatible inputs or dimensions.
            'PSS generation failed for NID2=%d at Fs=%.2f MS/s.', ...
            id2,Fs/1e6);
        assert(firstNonzero+Nfft-1 <= numel(ssbWave), ...            % Reject incompatible inputs or dimensions.
            'PSS template truncated for NID2=%d.',id2);

        v = double(ssbWave(firstNonzero:firstNonzero+Nfft-1));       % Extract exactly Nfft samples beginning at the detected onset.
        vNorm = norm(v);                                             % Measure the template energy norm for unit-energy normalization.
        assert(vNorm > 0 && isfinite(vNorm), 'Invalid PSS waveform norm.');
        v = single(v/vNorm);                                         % Store the unit-energy PSS in complex single precision.
        assert(numel(v)==Nfft && all(isfinite(v)), 'Invalid PSS template.');

        % Write the complex template as interleaved little-endian floats.
        % The receiver expects exactly two float32 values per complex sample.
        outFile = fullfile(dataDir, sprintf('pss_nid2_%d_%d.fc32',id2,Nfft));            % Construct a platform-independent file path.
        fid = fopen(outFile,'wb','ieee-le');                         % Open the file using the requested access and byte order.
        assert(fid>=0,'Cannot create: %s',outFile);                  % Reject incompatible inputs or dimensions.
        interleavedIQ = zeros(2*Nfft,1,'single');                    % Preallocate a zero-filled array of the required size.
        interleavedIQ(1:2:end) = real(v);                            % Place real parts at the odd float indices.
        interleavedIQ(2:2:end) = imag(v);                            % Place imaginary parts at the even float indices.
        nWritten = fwrite(fid,interleavedIQ,'single');               % Write the interleaved float32 template to disk.
        fclose(fid);
        assert(nWritten==2*Nfft,'Short write to %s.',outFile);       % Reject incompatible inputs or dimensions.

        fileInfo = dir(outFile);
        assert(fileInfo.bytes==8*Nfft, ...                           % Reject incompatible inputs or dimensions.
            'Unexpected file size for %s.',outFile);
        fprintf('NID2=%d | %s | onset=%d | %d complex samples | %d bytes | norm=%.7f\n', ...
            id2,outFile,firstNonzero,Nfft,fileInfo.bytes,norm(double(v)));
    end
end

fprintf('\nGenerated six .fc32 templates in the data directory.\n');
fprintf('Use matching-length templates with the receiver sample rate.\n');
