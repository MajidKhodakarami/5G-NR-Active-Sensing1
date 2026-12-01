% Evaluate the Doppler Fourier sum using one FFT per symbol column.
% Compensate the physical column offsets before summation; CLEAN reuses this transform.
function Y=radarColumnFFT(X,t,f)
    t=double(t(:)); f=double(f(:)); X=double(X);                     % Convert to double precision for numerical operations.
    ns=40; nm=14; Tslot=0.5e-3; nd=numel(f);                         % Set slot count, symbol count, slot period and number of Doppler bins.
    assert((size(X,1)==ns*nm || (size(X,1)==ns && size(X,2)==nm)) && numel(t)==ns*nm, ...                    % Reject incompatible inputs or dimensions.
        'Column FFT requires the complete 40x14 chronological grid');
    assert(nd>=ns,'Doppler FFT must not truncate the slot sequence');

    % Cache the verified time geometry and phase matrix.
    % Repeated residual transforms in CLEAN can reuse this geometry.
    persistent cachedT cachedF phase                                 % Retain these values between calls to avoid recomputation.
    if ~isequal(t,cachedT) || ~isequal(f,cachedF)
        T=reshape(t,nm,ns).';                                        % Recover the 40-by-14 physical timestamp matrix.
        tau=T(1,:);                                                  % Take the symbol-center offsets from the first slot.
        expectedT=(0:ns-1).'*Tslot+tau;                              % Construct the periodic slot geometry required by the column FFT.
        expectedF=((0:nd-1).'-floor(nd/2))/(nd*Tslot);               % Construct the centered FFT frequency grid for the same slot period.
        assert(all(isfinite(t)) && max(abs(T(:)-expectedT(:)))<1e-12, ...                % Reject incompatible inputs or dimensions.
            'Column FFT requires identical symbol offsets in every slot');
        assert(all(isfinite(f)) && max(abs(f-expectedF))<1e-9, ...   % Reject incompatible inputs or dimensions.
            'Column FFT requires the centered 2-kHz slot-FFT frequency grid');
        phase=exp(-1j*2*pi*f*tau);                                   % Phase-correct each column for its symbol time offset.
        cachedT=t; cachedF=f;                                        % Save the geometry for later transforms with identical axes.
    end

    % Convert input to the native slot-symbol-range array.
    % The first dimension is the FFT axis; the second is coherently combined.
    if size(X,1)==ns && size(X,2)==nm
        grid=X;                                                      % Reuse an already native slot-by-symbol-by-range input.
    else
        grid=permute(reshape(X,nm,ns,size(X,2)),[2 1 3]);            % Reshape and reorder axes to match the required grid.
    end

    % Perform the independent column transforms and phase alignment.
    % Sum over the symbol dimension to obtain Doppler-by-range output.
    Dm=fftshift(fft(grid,nd,1),1);                                   % FFT along slot rows; center negative and positive frequencies.
    Y=reshape(sum(Dm.*phase,2),nd,size(grid,3));                     % Sum phase-corrected columns into Doppler-by-range output.
    assert(isequal(size(Y),[nd,size(grid,3)]),'Column FFT output size mismatch');
end
