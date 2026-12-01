% Construct the spectral weighting for linear range correlation.
% The same taper is used by the comparison estimator and its measured-response model.
function [H,base]=cmpRangeTaper(x,nfft,o)
    X=fft(double(x(:)),nfft);                                        % Compute the reference spectrum on the correlation FFT grid.
    base=X;                                                          % Return the unweighted reference spectrum to the caller.
    H=ones(nfft,1);                                                  % Initialize the unity (rectangular) spectral weighting.
    if strcmpi(o.rangeWindow,'none'),return;end                      % Return early when the result is already determined.
    B=cmpFrequencyWindow(nfft,o.Fs,o.occupiedBandwidthHz,o.rangeWindow);                 % Evaluate the chosen taper on the allocated subcarrier band.
    p=abs(X).^2;                                                     % Compute reference spectral power for gain compensation.
    H=B*(sum(p)/max(sum(p.*B),eps));                                 % Preserve the zero-delay reference autocorrelation gain.
end

% Evaluate the spectral taper on the allocated band.
% Return FFT-ordered weights to the correlation taper builder.
function B=cmpFrequencyWindow(nfft,Fs,bw,window)
    if strcmpi(window,'none'),B=ones(nfft,1);return;end              % Return early when the result is already determined.
    f=((-nfft/2):(nfft/2-1)).'*(Fs/nfft);                            % Build the centered frequency axis in Hz.
    inside=abs(f)<=bw/2; u=2*pi*f(inside)/bw;                        % Select allocated-band bins and calculate the normalized angular coordinate.
    B=zeros(nfft,1);                                                 % Set weights outside the occupied band to zero.
    switch lower(window)                                             % Select the requested processing or display option.
        case 'hann',B(inside)=0.5*(1+cos(u));                        % Apply the raised-cosine spectral taper.
        case 'blackman',B(inside)=0.42+0.5*cos(u)+0.08*cos(2*u);     % Apply the three-term Blackman taper.
        otherwise,error('Unsupported comparison range window');
    end
    B=ifftshift(B);                                                  % Convert centered frequency weights to ordinary FFT ordering.
end
