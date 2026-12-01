% Select the NR waveform and recording paths.
% The receiver derives FFT size, timing and file names from the selected sample rate.
dataDir = fullfile(rootDir,'data');                                  % Directory containing the project inputs.
Fs = 30.72e6;                                                        % Sampling frequency in samples per second.

scsKHz = 30;                                                         % Subcarrier spacing in kilohertz.
if Fs == 15.36e6
    channelBandwidthMHz = 10;                                        % Nominal channel bandwidth in MHz.
    numPRB = 24;                                                     % Number of allocated resource blocks.
elseif Fs == 30.72e6
    channelBandwidthMHz = 20;                                        % Nominal channel bandwidth in MHz.
    numPRB = 51;                                                     % Number of allocated resource blocks.
else
    error('Unsupported sample rate %.9g Hz. Choose 15.36e6 or 30.72e6.',Fs);             % Report the exceptional condition.
end
Nfft = round(Fs/(scsKHz*1e3));                                       % Useful OFDM symbol length in samples.
assert(ismember(Nfft,[512 1024]) && abs(Fs-Nfft*scsKHz*1e3)<1, ...   % Reject incompatible inputs or dimensions.
    'Incompatible FFT size / sampling rate / SCS');

fileRef = fullfile(dataDir,sprintf('ch0_nr_reference_200ms_%d.fc32',Nfft));              % Reference-channel FC32 path.
fileEcho = fullfile(dataDir,sprintf('ch1_nr_multitarget_echo_200ms_%d.fc32',Nfft));      % Surveillance-channel FC32 path.
if ~isfile(fileRef) || ~isfile(fileEcho)
    rootRef = fullfile(rootDir,sprintf('ch0_nr_reference_200ms_%d.fc32',Nfft));          % Reference-channel FC32 path.
    rootEcho = fullfile(rootDir,sprintf('ch1_nr_multitarget_echo_200ms_%d.fc32',Nfft));  % Surveillance-channel FC32 path.
    if isfile(rootRef) && isfile(rootEcho)
        fileRef = rootRef; fileEcho = rootEcho;                      % Reference-channel FC32 path.
    end
end

% Derive physical OFDM timing and range modes.
% Segmentation and range correlation use these lengths; extension does not alter symbol stride.
cpScale = Nfft/512;                                                  % Scale sample counts with the selected FFT size.
longCP = 44*cpScale;                                                 % Long cyclic prefix length in samples.
shortCP = 36*cpScale;                                                % Short cyclic prefix length in samples.
numSlots = 40;                                                       % Slots in one 20 ms coherent interval.
symsPerSlot = 14;                                                    % OFDM symbols per slot.
runSelfTestOnly = false;                                             % Run synthetic tests instead of reading IQ.
displayRange_m = [0 500];                                            % Requested search and display range in metres.
removeCP = false;                                                    % Select CP removal before correlation.
rangeMaxLag = ceil(2*displayRange_m(2)*Fs/299792458);                % Maximum positive correlation lag in samples.
L = 0;                                                               % Extra real surveillance samples; zero selects no extension.
assert(isscalar(removeCP) && (removeCP==0 || removeCP==1));          % Reject incompatible inputs or dimensions.
assert(isscalar(L) && isfinite(L) && L>=0 && L==floor(L));           % Reject incompatible inputs or dimensions.
assert(isscalar(rangeMaxLag) && isfinite(rangeMaxLag) && rangeMaxLag>=1 && ...           % Reject incompatible inputs or dimensions.
    rangeMaxLag==floor(rangeMaxLag),'rangeMaxLag must be a positive integer');
if removeCP
    assert(rangeMaxLag<Nfft, 'Mode 1 requires max lag < Nfft; reduce display range.');
else
    assert(rangeMaxLag<Nfft+shortCP+L, ...                           % Reject incompatible inputs or dimensions.
        'Requested lag exceeds shortest extended observation; increase L or reduce range.');
end
assert(~removeCP || L==0,'Mode 1 requires L=0');
processingMode=1+double(~removeCP)+double(L>0);                      % Identify the selected CP and extension mode.
maxStored=Nfft+double(~removeCP)*longCP;                             % Common storage length including trailing padding.
if L>0 && L<rangeMaxLag
    warning('Full overlap only through lag L; larger searched delays use partial overlap.');
end
cpiSamples = round(0.020*Fs);                                        % Samples in one 20 ms CPI.
pssOffsetFromFrameStart = (Nfft+longCP)+3*(Nfft+shortCP);            % PSS onset offset relative to the CPI start.
assert(L<=pssOffsetFromFrameStart, ...                               % Reject incompatible inputs or dimensions.
    'Extension too long for existing PSS/ring scheduling');
assert(numSlots*(14*Nfft+longCP+13*shortCP)==cpiSamples, ...         % Reject incompatible inputs or dimensions.
    'OFDM symbol lengths do not add up to a 20-ms CPI');
fprintf('Range mode %d | removeCP=%d | extension=%d | max lag=%d\n',processingMode,removeCP,L,rangeMaxLag);
fprintf('MODE: Fs=%.2f MS/s | channel BW=%d MHz | PRBs=%d | FFT=%d | CP=%d/%d | CPI=%d samples\n', ...
    Fs/1e6,channelBandwidthMHz,numPRB,Nfft,longCP,shortCP,cpiSamples);

% Configure streaming and synchronization thresholds.
% The ring reader and PSS state machine use these sample counts and acceptance gates.
chunkSamples=round(0.001*Fs);                                        % Samples per paired file read.
ringCapacity=2*cpiSamples;                                           % Circular-buffer capacity per channel in samples.
initialSearchSamples=cpiSamples+Nfft;                                % Initial search length spanning a full PSS period.
trackSearchRadiusSamples=round(128*Fs/15.36e6);                      % Tracking search half-width in samples.
minPssMetric=0.18;                                                   % Minimum normalized PSS match accepted.
pssFrequencyHz=[-60 -30 0 30 60]*1e3;                                % Frequency hypotheses used for detection only, in Hz.
minPssPeakToMedian=4.0;                                              % Minimum peak-to-median correlation ratio.
maxMissedPSS=2;                                                      % Miss limit before returning to acquisition.
maxSensingFrames=inf;                                                % Maximum number of complete CPIs to process.
plotLatestResult=true;                                               % Enable plotting of the latest completed CPI.

% Configure the common radar-map display.
% Plotting consumes these settings without changing complex estimator outputs.
waterfallColorRange_dB=[-60 0];                                      % Shared lower and upper display limits in dB.
waterfallColorReference='peak';                                      % Choose peak-relative or absolute display units.
waterfallColormap='turbo';                                           % Select the range-Doppler display palette.
show3DWaterfall=true;                                                % Enable the optional three-dimensional display.
waterfall3DStage='clean';                                            % Select which estimator is shown in 3-D.
waterfall3DRangeStride=2;                                            % Display every specified range-bin step.
waterfall3DDopplerStride=2;                                          % Display every specified Doppler-bin step.
waterfall3DView=[45 35];                                             % Surface-view azimuth and elevation in degrees.

% Choose eligible observations and leakage cancellation.
% The mask and CPI-wide least-squares stages use these controls before correlation.
selectedSymbol=1;                                                    % One-based symbol column for the diagnostic baseline.
manualZeroCols=[];                                                   % Optional one-based symbol columns to exclude.
manualZeroRows=[];                                                   % Optional one-based slot rows to exclude.
zeroNonDLRows=false;                                                 % Exclude rows with a non-DL selected symbol.
zeroSSBRows=false;                                                   % Optionally exclude the row containing the SSB.
removeStaticClutter=false;                                           % Enable subtraction of the active slow-time mean.
cancelDirectPath=true;                                               % Select direct-path cancellation for the main map.
directPathLags=0;                                                    % Reference delay taps used for the leakage model.
minDirectPathCoherence=0.40;                                         % Minimum CPI-wide coherence for leakage subtraction.

% Set range taper and Doppler estimator parameters.
% These settings drive the shared correlation, column FFT and iterative CLEAN stages.
rangeWindow='blackman';                                              % Frequency-domain correlation taper selection.
occupiedBandwidthHz=numPRB*12*scsKHz*1e3;                            % Allocated subcarrier bandwidth in Hz.
nDopplerFFT=256*2;                                                   % Number of centered Doppler FFT samples.
assert(nDopplerFFT>=numSlots && mod(nDopplerFFT,2)==0, ...           % Reject incompatible inputs or dimensions.
    'Use an even Doppler FFT length >= number of slots');
dopplerWindow='hann';                                                % Slow-time window selection.
enableDopplerClean=true;                                             % Enable the waveform-aware iterative estimator.
dopplerCleanIterations=3;                                            % Maximum CLEAN iterations per range bin.
dopplerCleanGain=0.8;                                                % Fraction of fitted amplitude removed each iteration.
dopplerCleanMinPeakToMedian=3.5;                                     % Minimum residual peak-to-median ratio for fitting.
cleanBeamFwhmHz=75;                                                  % Gaussian restoration full width at half maximum in Hz.
carrierFrequencyHz=3604.8e6;                                         % RF carrier frequency used in the Doppler model.
fprintf('Effective settings: range=%s | Doppler=%s | DPC=%d | CLEAN=%d | static removal=%d\n', ...
    rangeWindow,dopplerWindow,cancelDirectPath,enableDopplerClean,removeStaticClutter);

% Set the range-profile plotting depth.
% This changes the diagnostic display rather than the correlation values.
rangeProfileDynamicRange_dB=160;                                     % Displayed range-profile depth in dB.

% Select evaluation methods and export options.
% The comparison stage reuses the recorded CPI and writes publication results.
runComparisons=true;                                                 % Enable shared-CPI estimator comparison.
comparisonEveryCPI=false;                                            % Evaluate every CPI instead of only the latest.
comparisonMethods={'M1','M2','M3'};                                  % Estimator IDs: FFT, lower-budget CLEAN, higher-budget CLEAN.
comparisonCleanIterations=[3 10];                                    % Per-range iteration limits for the two CLEAN methods.
comparisonPlots=true;                                                % Enable comparison figures.
ieeeExport=true;                                                     % Enable publication graphics export.
ieeeFont='Times New Roman';                                          % Publication figure font family.
ieeeFontSize=8;                                                      % Publication font size in points.
ieeeProfileSize_cm=[8.8 7.5];                                        % Publication figure dimensions in centimetres.
ieeeMapSize_cm=[17.8 6.0];                                           % Publication figure dimensions in centimetres.
ieeeResolution=1200;                                                 % Raster figure resolution in dots per inch.
comparisonSave=true;                                                 % Enable MAT and comparison CSV export.
comparisonOutputDir=fullfile(rootDir,'results');                     % Directory for evaluation outputs.

% Define the known simulation scene.
% The evaluation code converts velocity to Doppler and uses the truth windows for errors.
truthRange_m   = [100; 200; 350; 300; 300; 300];                     % Known target ranges in metres.
truthSpeed_mps = [ 21; -13;   0;  17;   0; -17];                     % Known radial target velocities in metres per second.

c0 = 299792458;                                                      % Set the speed of light in metres per second.
truthDoppler_Hz = ...                                                % Known target Doppler frequencies in Hz.
    2 * truthSpeed_mps * carrierFrequencyHz / c0;

comparisonTruth = [truthRange_m, truthDoppler_Hz];                   % Ground truth rows: range in metres and Doppler in Hz.

comparisonTargetRange_m = 350;                                       % Anchor range for detailed comparison cuts.
comparisonTargetDopplerHz = truthDoppler_Hz(3);                      % Anchor Doppler for detailed comparison cuts.

% Configure target search and metric windows.
% The evaluators use the same spatial and Doppler regions across methods.
comparisonSearchRange_m=[10 Inf];                                    % Bounds for selecting the common evaluation anchor.
comparisonSearchDopplerHz=[-Inf Inf];                                % Bounds for selecting the common evaluation anchor.
comparisonPeakRangeHalfWidth_m=20;                                   % Range half-width for locating a peak near the anchor, in metres.
comparisonPeakDopplerHalfWidthHz=75;                                 % Doppler half-width for locating a peak near the anchor, in Hz.
comparisonBackgroundRangeHalfWidth_m=200;                            % Range half-width of the background-power region, in metres.
comparisonBackgroundDopplerHalfWidthHz=400;                          % Doppler half-width of the background-power region, in Hz.
comparisonGuardRange_m=25;                                           % Exclude target-neighbourhood range samples from background estimates.
comparisonGuardDopplerHz=100;                                        % Exclude target-neighbourhood Doppler samples from background estimates.
comparisonMainlobeRangeHalfWidth_m=20;                               % Define the fixed range-cut mainlobe exclusion width in metres.
comparisonMainlobeDopplerHalfWidthHz=100;                            % Define the fixed Doppler-cut mainlobe exclusion width in Hz.

% Configure optional constant-false-alarm detection.
% The comparison stage uses these guard, training and truth-association settings.
comparisonEnableCFAR=false;                                          % Enable optional CA-CFAR detection and detection metrics.
comparisonCFARGuard=[3 3];                                           % Guard-cell half-widths in Doppler and range bins.
comparisonCFARTraining=[8 10];                                       % Training-cell extents in Doppler and range bins.
comparisonCFARPfa=1e-4;                                              % Nominal per-cell false-alarm probability.
comparisonCFARMinTrainingFraction=0.50;                              % Required fraction of available training cells.
comparisonNoiseOnlyROI=[];                                           % Optional known target-free evaluation region.
comparisonTruthRangeTolerance_m=25;                                  % Maximum range difference for optional truth association, in metres.
comparisonTruthDopplerToleranceHz=75;                                % Maximum Doppler difference for optional truth association, in Hz.
comparisonWaveformPSF='tapered';                                     % Select the measured diagonal-response approximation.

% Package comparison settings into one structure.
% The evaluator receives a consistent snapshot of the current receiver configuration.
cmpOpts=struct('methods',{comparisonMethods},'Nfft',Nfft,'Fs',Fs, ...                    % Group related values into named structure fields.
    'longCP',longCP,'selectedSymbol',selectedSymbol, ...
    'rangeMaxLag',rangeMaxLag,'rangeWindow',rangeWindow, ...
    'occupiedBandwidthHz',occupiedBandwidthHz,'dopplerWindow',dopplerWindow, ...
    'nDopplerFFT',nDopplerFFT,'removeStaticClutter',removeStaticClutter, ...
    'cancelDirectPath',cancelDirectPath,'directPathLags',directPathLags, ...
    'cleanIterations',dopplerCleanIterations,'cleanGain',dopplerCleanGain, ...
    'cleanMinRatio',dopplerCleanMinPeakToMedian,'cleanFwhmHz',cleanBeamFwhmHz, ...
    'carrierHz',carrierFrequencyHz,'targetRange',comparisonTargetRange_m, ...
    'targetDoppler',comparisonTargetDopplerHz,'searchRange',comparisonSearchRange_m, ...
    'searchDoppler',comparisonSearchDopplerHz,'peakRange',comparisonPeakRangeHalfWidth_m, ...
    'peakDoppler',comparisonPeakDopplerHalfWidthHz, ...
    'backgroundRange',comparisonBackgroundRangeHalfWidth_m, ...
    'backgroundDoppler',comparisonBackgroundDopplerHalfWidthHz, ...
    'guardRange',comparisonGuardRange_m,'guardDoppler',comparisonGuardDopplerHz, ...
    'mainlobeRange',comparisonMainlobeRangeHalfWidth_m, ...
    'mainlobeDoppler',comparisonMainlobeDopplerHalfWidthHz, ...
    'enableCFAR',comparisonEnableCFAR,'cfarGuard',comparisonCFARGuard, ...
    'cfarTraining',comparisonCFARTraining,'cfarPfa',comparisonCFARPfa, ...
    'cfarMinTrainingFraction',comparisonCFARMinTrainingFraction, ...
    'noiseOnlyROI',comparisonNoiseOnlyROI,'truth',comparisonTruth, ...
    'truthRangeTolerance',comparisonTruthRangeTolerance_m, ...
    'truthDopplerTolerance',comparisonTruthDopplerToleranceHz, ...
    'waveformPSF',comparisonWaveformPSF,'comparisonCleanIterations',comparisonCleanIterations);

% Validate the receiver configuration.
% Reject inconsistent dimensions and mask indices before opening the input files.
assert(chunkSamples>=1 && chunkSamples<=ringCapacity);               % Reject incompatible inputs or dimensions.
assert(isscalar(selectedSymbol) && selectedSymbol==floor(selectedSymbol) ...             % Reject incompatible inputs or dimensions.
    && selectedSymbol>=1 && selectedSymbol<=14);
assert(ringCapacity==2*cpiSamples);                                  % Reject incompatible inputs or dimensions.
assert(isnumeric(manualZeroCols) && all(isfinite(manualZeroCols(:))) && ...              % Reject incompatible inputs or dimensions.
    all(manualZeroCols(:)>=1 & manualZeroCols(:)<=symsPerSlot & ...
    manualZeroCols(:)==floor(manualZeroCols(:))), ...
    'manualZeroCols must contain MATLAB column indices 1..14');
assert(~ismember(selectedSymbol,manualZeroCols), ...                 % Reject incompatible inputs or dimensions.
    'selectedSymbol is excluded; select a retained baseline column');
fprintf('Excluded MATLAB columns: %s\n',mat2str(manualZeroCols));
assert(displayRange_m(1)>=0 && displayRange_m(2)>displayRange_m(1) && ...                % Reject incompatible inputs or dimensions.
    displayRange_m(2)<=rangeMaxLag*299792458/(2*Fs), ...
    'Increase rangeMaxLag or reduce displayRange_m.');
