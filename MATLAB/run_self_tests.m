% Launch the independent numerical checks.
% Resolve DSP and evaluation functions without requiring recorded IQ or PSS files.
rootDir=fileparts(mfilename('fullpath'));                            % Project directory resolved from the script path.
if isempty(rootDir),rootDir=pwd;end                                  % Use the current folder if the script path is unavailable.
addpath(fullfile(rootDir,'dsp'),fullfile(rootDir,'evaluation'), ...  % Make the project modules available to MATLAB.
    fullfile(rootDir,'io'),fullfile(rootDir,'tests'));
runRangeModeSelfTest();                                              % Run the range-mode numerical assertions.
runComparisonSelfTest();                                             % Run the Doppler and comparison numerical assertions.
