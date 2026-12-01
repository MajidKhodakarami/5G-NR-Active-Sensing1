% Initialize the offline sensing receiver.
% Load its configuration, run the recording pipeline and publish the resulting diagnostics.
clearvars; clc; close all;                                           % Reset workspace variables, command output and figures.
rootDir=fileparts(mfilename('fullpath'));                            % Project directory resolved from the script path.
if isempty(rootDir),rootDir=pwd;end                                  % Use the current folder if the script path is unavailable.
addpath(fullfile(rootDir,'io'),fullfile(rootDir,'dsp'), ...          % Make the project modules available to MATLAB.
    fullfile(rootDir,'evaluation'),fullfile(rootDir,'visualization'), ...
    fullfile(rootDir,'internal'),fullfile(rootDir,'tests'));
set(groot,'DefaultFigureWindowStyle','docked');

sensing_config;                                                      % Load and validate receiver settings in this workspace.
if runSelfTestOnly
    runRangeModeSelfTest();                                          % Run the range-mode numerical assertions.
    runComparisonSelfTest();                                         % Run the Doppler and comparison numerical assertions.
    return;
end

try                                                                  % Protect the operation so errors can be handled safely.
    process_recordings;                                              % Read, synchronize and process the paired recordings.
catch ME                                                             % Capture the exception so the file handles can be released.
    clear filesCleanup;                                              % Release the cleanup object and close both recording files.
    rethrow(ME);                                                     % Propagate the original exception after cleanup.
end
clear filesCleanup;                                                  % Release the cleanup object and close both recording files.
report_sensing_results;                                              % Generate diagnostics and evaluation outputs.
