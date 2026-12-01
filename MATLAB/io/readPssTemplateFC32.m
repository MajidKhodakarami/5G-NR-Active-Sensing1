% Read one normalized complex PSS reference from disk.
% The template bank uses it for frequency-hypothesis matched filtering.
function templ=readPssTemplateFC32(filename,expectedSamples)
    assert(isfile(filename),'Missing PSS .fc32 file: %s',filename);  % Reject incompatible inputs or dimensions.
    f=fopen(filename,'rb','ieee-le');assert(f>=0,'Cannot open %s',filename);             % Open the file using the requested access and byte order.
    cleanup=onCleanup(@()fclose(f));                                 % Keep files closed when the cleanup object is released.
    a=fread(f,inf,'single=>single');                                 % Read binary values with the specified shape and precision.
    assert(numel(a)==2*expectedSamples, ...                          % Reject incompatible inputs or dimensions.
        'Template must contain %d complex samples: %s',expectedSamples,filename);
    templ=complex(a(1:2:end),a(2:2:end));templ=templ(:);
    assert(all(isfinite(templ)) && norm(double(templ))>0, ...        % Reject incompatible inputs or dimensions.
        'Invalid PSS template: %s',filename);
    templ=single(double(templ)/norm(double(templ)));                 % Convert to single precision for storage.
end
