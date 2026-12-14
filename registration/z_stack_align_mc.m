function zstack = z_stack_align_mc(stacks, outDir, cfg)
% Z_STACK_ALIGN_MC  Motion correction and alignment of the z stacks of one
% imaging field (Scanbox .sbx), and their match to the field's session movie.
%
%   zstack = z_stack_align_mc(stacks, outDir, cfg)
%
% Called by batch_2p_Calcium.m for every field (rid) with z stacks; can be run
% on its own. Writes into outDir\z_stack (overwriting).
%
% INPUTS
%   stacks  struct array, one element per stack of the field (as
%           sbx_method.findRecordings returns in recs.zstacks):
%             rid      recording id, e.g. '001'
%             sbx      .sbx path, without extension
%             color    'red' (the stack that saved the red channel) or 'green'
%             channel  PMT channel the stack is for (red = refChannel, green = funcChannel)
%           Only that channel of a stack is written. If the red stack also saved
%           green and zstack.registerOnGreen is on, its shifts are measured on
%           that green channel (sharper, and the same channel as the green stack)
%           and applied to red; the green channel itself is not written.
%   outDir  the field's session folder (the one with mc_diagnostics); outputs
%           go to outDir\z_stack. If outDir holds the session movie
%           (ConcatenatedMovie_MC.tif + _shifts.mat, from sbx_motion_correct), the
%           stacks are matched to it (step 5); the red depth also needs
%           ref_field_MC_registeration.tif there.
%   cfg     struct; missing fields take the defaults in brackets
%             crop         ([1 80 Inf Inf]) raw-frame crop [row1 col1 row2 col2]
%             funcChannel  (1) green PMT channel
%             refChannel   (2) red PMT channel
%             zstack.framesPerPlane ([]) n = a new plane every n frames (frames
%                          0..n-1 = plane 1, ...); [] = plane changes read from the
%                          knobby schedule in the stack's info .mat
%             zstack.stepUm   ([]) z step per plane (um) with framesPerPlane;
%                          [] = from the schedule if constant, else NaN
%             zstack.dropFrames (2) frames dropped after every z move
%             zstack.nIter    (3) template iterations within each plane
%             zstack.outlierMAD (3) frames more than this many robust SDs below the
%                          median correlation with the plane template are dropped
%             zstack.maxShift (20) px, largest shift searched (frames, planes, stacks)
%             zstack.matchMaxShift (100) px, the same for the match to the session: the
%                          stack is a separate recording and can sit tens of px away
%             zstack.bidi     (true) correct the even/odd scan-line offset
%             zstack.registerOnGreen (true) red stack that also saved green: shifts
%                          from its green channel; false = from its red channel
%             zstack.maxPlaneOffset (3) planes searched between the two stacks
%             zstack.matchHalfWidth (1) depth-matched red = matched plane +- this
%             zstack.depthTolPlanes (1) green and red depths further apart than
%                          this many planes are flagged (DEPTH MISMATCH, in red)
%             zstack.parallel (true) parfor over the planes of a stack (step 2), the
%                          plane offsets (step 4) and the planes of the depth match
%                          (step 5), on the open pool (else as MATLAB's parallel
%                          preferences say); if a parfor fails it is rerun
%                          serially. Inside a parfor of the caller these run
%                          serially (MATLAB does not nest parfor).
%
% STEPS
%   1 planes     every n frames (framesPerPlane) or from the knobby schedule; a
%                last plane far longer / shorter than the rest is trimmed / dropped
%   2 in plane   (registration channel) rigid sub-pixel shifts to a template
%                (phase correlation, smoothed, parabolic peak), template rebuilt
%                from the aligned frames nIter times; outlier frames dropped; the
%                stack's own channel shifted by those shifts and averaged
%   3 planes     each plane aligned to its already aligned neighbours, outward from
%                the middle plane, on band-passed images.
%                Check: first vs last plane against two halves of one plane (warns
%                if z probably did not move)
%   4 stacks     the green stack onto the red stack's grid, when both were
%                registered on green (plane offset recorded, one xy shift applied)
%   5 session    depth matched separately per colour (stack cropped to the session
%                rectangle, rigid shift per plane, band-passed correlation):
%                  green: session mean image vs the green stack
%                  red:   ref_field_MC_registeration.tif (red reference on the
%                         session grid) vs the red stack
%                both reported; a difference > depthTolPlanes is flagged.
%                Stacks on the session grid: crop to the session rectangle, then one
%                rigid shift for all planes: the green stack's from the green match;
%                the red stack's from the green match too if it was aligned to the
%                green stack (step 4), else from its own red match.
%                zstack_green_matched / zstack_red_matched: planes around the green
%                depth (the red stack's at its red depth if its planes cannot be
%                mapped to the green depth), averaged
%   movies       red / green overlay, one frame per plane
%
% OUTPUT FILES (outDir\z_stack)
%   on the stack grid (raw frame inside cfg.crop), one page per plane, uint16:
%     zstack_red.tif, zstack_green.tif   each stack in its own colour
%     zstack_merged.tif             red / green overlay per plane (RGB); only if
%                                   the two stacks were aligned to each other
%   with a session, on its grid (same pixels as ConcatenatedMovie_MC.tif):
%     zstack_red_session.tif, zstack_green_session.tif
%     zstack_green_matched.tif      green at the session's depth (one image)
%     zstack_red_matched.tif        red at that depth = depth-matched red reference
%     merged_channel_zstack.tif     session mean (green) + zstack_red_matched (RGB)
%     zstack_merged_session.tif     red / green overlay per plane (RGB)
%   zstack_info.mat                 'zstack' (= the output)
%
% OUTPUT
%   zstack  rid; stacks (per stack: planes, frame and plane shifts, frames kept,
%           quality, scan-phase shift, grid); files; gridRaw; validMask (pixels
%           covered in every frame of every plane); match ([] without a session):
%           green / red (depth, correlation per plane, shift, per matched stack
%           channel), comparison (red - green depth, agree), sessionGrid (shift
%           used per stack), greenPlanes, redPlanes / redDepthFrom / redFile;
%           settings
%
% Needs sbx_method (this folder) and the Image Processing Toolbox.

cfg = fillDefaults(cfg);
z = cfg.zstack;
zs = stacks;
sessDir = outDir;                         % session folder: inputs of step 5
zDir = fullfile(sessDir, 'z_stack');      % every output
if ~isfolder(zDir), mkdir(zDir); end

% 1-3: every stack on its own
st = [];
for k = 1:numel(zs)
    fprintf('  %s stack %s\n', zs(k).color, nameOf(zs(k).sbx));
    st = [st, correctStack(zs(k), cfg)]; %#ok<AGROW>
end

% 4: the other stack onto the grid of the red stack
iBase = find(strcmp({st.color}, 'red'), 1);
if isempty(iBase), iBase = 1; end
for k = setdiff(1:numel(st), iBase)
    st(k) = alignToBase(st(k), st(iBase), cfg);
end

files = struct('name', {}, 'color', {}, 'channel', {});
for k = 1:numel(st)
    nm = ['zstack_' st(k).color '.tif'];
    writeStack16(fullfile(zDir, nm), st(k).vol);
    files(end+1) = struct('name', nm, 'color', st(k).color, 'channel', st(k).outChannel); %#ok<AGROW>
end
% red / green overlay per plane, on the stack grid
onBase = arrayfun(@(k) k == iBase || ~isempty(st(k).toBase), 1:numel(st));
mergedStackMovie(fullfile(zDir, 'zstack_merged.tif'), st, iBase, cfg, onBase, {st.vol});

validMask = st(iBase).valid;
for k = setdiff(1:numel(st), iBase)
    if isequal(size(st(k).valid), size(validMask)), validMask = validMask & st(k).valid; end
end

% 5: session depth and depth-matched red reference
match = [];
mcPath = fullfile(sessDir, 'ConcatenatedMovie_MC.tif');
if isfile(shiftsFile(mcPath))
    match = matchSession(st, iBase, mcPath, zDir, cfg);
else
    fprintf('  o no session motion correction in %s: stacks not matched to a session\n', sessDir);
end

zstack = struct('rid', zs(1).rid, ...
    'stacks', rmfield(st, {'vol', 'regVol'}), ...  % per stack: planes, shifts, quality (see correctStack)
    'files', files, ...                   % stack tifs on the stack grid
    'gridRaw', st(iBase).rc, ...          % [row1 col1 row2 col2] raw-frame px of the stack grid
    'validMask', validMask, ...
    'match', match, ...                   % session depth match ([] without a session)
    'settings', z);
save(fullfile(zDir, 'zstack_info.mat'), 'zstack');
end


%% LOCAL FUNCTIONS

function cfg = fillDefaults(cfg)
    top = struct('crop', [1 80 Inf Inf], 'funcChannel', 1, 'refChannel', 2);
    zd = struct('framesPerPlane', [], 'stepUm', [], 'dropFrames', 2, 'nIter', 3, ...
        'outlierMAD', 3, 'maxShift', 20, 'matchMaxShift', 100, 'bidi', true, 'maxPlaneOffset', 3, 'matchHalfWidth', 1, ...
        'depthTolPlanes', 1, 'parallel', true, 'registerOnGreen', true);
    for f = fieldnames(top)'
        if ~isfield(cfg, f{1}), cfg.(f{1}) = top.(f{1}); end
    end
    if ~isfield(cfg, 'zstack'), cfg.zstack = struct(); end
    for f = fieldnames(zd)'
        if ~isfield(cfg.zstack, f{1}), cfg.zstack.(f{1}) = zd.(f{1}); end
    end
end

function p = shiftsFile(tifPath)
    [d, n] = fileparts(tifPath);
    p = fullfile(d, [n '_shifts.mat']);
end

function n = nameOf(paths)
    % file name without folder or extension (char or cell)
    [~, n] = cellfun(@fileparts, cellstr(paths), 'UniformOutput', false);
    if ischar(paths), n = n{1}; end
end

function S = correctStack(zs, cfg)
    % One stack -> S.vol: [H W nPlanes] single of the stack's own channel
    % (zs.channel), S.regVol: the same for the registration channel, + the record.
    z = cfg.zstack;
    info = sbx_method.info(zs.sbx);
    [edges, zRel, src] = zstackPlanes(zs.sbx, info.nFramesDisk, z);
    nPl = numel(edges) - 1;
    regCh = zs.channel;                       % shifts from the stack's own channel, or
    if z.registerOnGreen && ismember(cfg.funcChannel, info.chs)
        regCh = cfg.funcChannel;              % from green if it was saved with it
    end
    chs = unique([regCh, zs.channel], 'stable');   % channels read: registration first
    iReg = 1;
    c = double(cfg.crop(:)');
    rc = [max(c(1:2), 1), min(c(3:4), [info.rows info.cols])];
    H = rc(3) - rc(1) + 1;
    W = rc(4) - rc(2) + 1;
    fprintf('    %d planes (%s), channel %d, shifts from channel %d\n', ...
        nPl, src, zs.channel, regCh);

    bidi = [0 0];
    if z.bidi
        B = sbx_method.bidiOffset(zs.sbx, 'channel', regCh, 'crop', rc);
        if B.reliable
            bidi = [-B.lag B.lag] / 2;        % [odd even] rows, as sbx_motion_correct
            fprintf('    scan-phase offset %+.2f px, applied\n', B.lag);
        else
            fprintf('    ! scan-phase estimate not reliable (lag %+.2f px, peak corr %.2f); not applied\n', ...
                B.lag, B.peakCorr);
        end
    end

    % 2: frames of every plane (planes in parallel)
    Rg = regSetup(H, W, z.maxShift);
    frs = cell(1, nPl);
    for p = 1:nPl
        fr = edges(p) + z.dropFrames : edges(p+1) - 1;   % 0-based frames on disk
        fr = fr(fr >= 1);                                % first frame of the file is incomplete
        if numel(fr) < 2
            error('Plane %d (frames %d-%d) has fewer than 2 frames left after dropping %d.', ...
                p, edges(p), edges(p+1) - 1, z.dropFrames);
        end
        frs{p} = fr;
    end
    nUsed = cellfun(@numel, frs);
    planeImg = cell(1, nPl);
    planeValid = cell(1, nPl);
    frameShifts = cell(nPl, 1);
    nKept = zeros(1, nPl);
    within = nan(1, nPl);
    pargs = {zs.sbx, regCh, chs, iReg, rc, bidi, info, Rg, z};
    try
        parfor (p = 1:nPl, poolSize(z))
            [planeImg{p}, planeValid{p}, frameShifts{p}, nKept(p), within(p)] = correctPlane(frs{p}, pargs{:});
        end
    catch ME
        if poolSize(z) == 0, rethrow(ME), end
        fprintf('    ! parallel plane correction failed (%s); running the planes serially\n', ME.message);
        for p = 1:nPl
            [planeImg{p}, planeValid{p}, frameShifts{p}, nKept(p), within(p)] = correctPlane(frs{p}, pargs{:});
        end
    end
    vol = repmat({nan(H, W, nPl, 'single')}, 1, numel(chs));
    valid = true(H, W);
    for p = 1:nPl
        for ci = 1:numel(chs)
            vol{ci}(:, :, p) = planeImg{p}{ci};
        end
        valid = valid & planeValid{p};
    end
    clear planeImg

    % 3: planes to each other
    [pShift, adjCorr] = alignPlanes(vol{iReg}, Rg);
    for ci = 1:numel(chs)
        vol{ci} = shiftFrames(vol{ci}, pShift);
    end
    vm = shiftFrames(repmat(single(valid), 1, 1, nPl), pShift);
    valid = all(vm > 0.999, 3);

    % quality: did z move? (first vs last plane against two halves of one plane)
    G = vol{iReg};
    rFL = corrValid(bandpass(G(:, :, 1)), bandpass(G(:, :, end)));
    rIn = median(within, 'omitnan');
    moved = ~(rFL > 0.8 * rIn);
    fprintf(['    frames kept per plane %d-%d of %d-%d; plane shifts up to %.1f px\n' ...
        '    correlation: two halves of a plane %.2f, adjacent planes %.2f, first vs last plane %.2f\n'], ...
        min(nKept), max(nKept), min(nUsed), max(nUsed), max(abs(pShift(:))), ...
        rIn, median(adjCorr, 'omitnan'), rFL);
    if ~moved
        fprintf(['    ! first and last planes are about as alike as two halves of one plane: ' ...
            'z probably did not move; check this stack\n']);
    end

    regVol = vol{iReg};
    vol = vol{chs == zs.channel};
    S = struct('sbx', [zs.sbx '.sbx'], 'color', zs.color, 'outChannel', zs.channel, ...
        'chs', zs.channel, 'regChannel', regCh, ...
        'nPlanes', nPl, 'planeSource', src, ...
        'planeFrames', [edges(1:end-1); edges(2:end) - 1]', ...  % [first last] 0-based frames of each plane
        'zRel_um', zRel, ...                  % z of each plane relative to the first (NaN = unknown)
        'nFramesUsed', nUsed, 'nFramesKept', nKept, ...
        'frameShifts', {frameShifts}, ...     % per plane [frame dy dx kept]
        'planeShifts', pShift, ...            % [dy dx] per plane, applied after the frame shifts
        'withinCorr', within, 'adjacentCorr', adjCorr, 'firstLastCorr', rFL, 'zMoved', moved, ...
        'bidiApplied', bidi, 'rc', rc, 'valid', valid, ...
        'toBase', [], ...                     % alignment to the red stack (other stack only)
        'vol', vol, 'regVol', regVol);        % removed before saving
end

function [imgs, v, fs, nk, rHalf] = correctPlane(fr, sbx, regCh, chs, iReg, rc, bidi, info, Rg, z)
    % One plane: frames fr (0-based) read on the registration channel, aligned
    % (alignFrames), every channel shifted by those shifts and averaged.
    % imgs{ci}: mean image per channel; v: pixels covered by every kept frame;
    % fs: [frame dy dx kept]; nk: frames kept; rHalf: two-halves correlation.
    Yr = single(sbx_method.read(sbx, fr, 'channel', regCh, 'crop', rc, 'bidi', bidi, 'info', info));
    [s, keep, rHalf] = alignFrames(Yr, Rg, z);
    imgs = cell(1, numel(chs));
    v = [];
    for ci = 1:numel(chs)
        if ci == iReg
            Y = Yr(:, :, keep);
        else
            Y = single(sbx_method.read(sbx, fr(keep), 'channel', chs(ci), 'crop', rc, ...
                'bidi', bidi, 'info', info));
        end
        A = shiftFrames(Y, s(keep, :));
        imgs{ci} = mean(A, 3, 'omitnan');
        if ci == iReg
            v = all(isfinite(A), 3);
        end
    end
    fs = [fr(:), s, keep(:)];
    nk = nnz(keep);
end

function n = poolSize(z)
    % parfor worker limit: Inf = all workers of the open pool (a pool is started
    % as MATLAB's parallel preferences say); 0 = run the loop in this MATLAB
    n = 0;
    if z.parallel
        n = Inf;
    end
end

function [edges, zRel, src] = zstackPlanes(sbx, nFrames, z)
    % Plane boundaries (0-based; plane p = frames edges(p) .. edges(p+1)-1) and z of
    % each plane (um, relative to the first). cfg.zstack.framesPerPlane wins; else
    % the knobby schedule of the info .mat (rows [dx dy dz da frame], a relative
    % move at each 'frame').
    S = load([sbx '.mat'], 'info');
    sched = [];
    if isfield(S.info, 'config') && isfield(S.info.config, 'knobby') ...
            && isfield(S.info.config.knobby, 'schedule')
        sched = double(S.info.config.knobby.schedule);
    end
    hasSched = size(sched, 2) >= 5 && any(sched(:, 5) > 0);
    if hasSched
        sched = sortrows(sched(sched(:, 5) > 0, :), 5);
    end
    if ~isempty(z.framesPerPlane)
        n = z.framesPerPlane;
        nPl = floor(nFrames / n);
        if nPl < 1
            error('%d frames: fewer than one plane of %d frames.', nFrames, n);
        end
        edges = (0:nPl) * n;
        if edges(end) < nFrames
            fprintf('    ! %d frame(s) after the last full plane, not used\n', nFrames - edges(end));
        end
        if hasSched && any(mod(sched(:, 5), n))
            fprintf('    ! the knobby schedule moves at frames %s, not every %d frames; using every %d\n', ...
                mat2str(sched(:, 5)'), n, n);
        end
        src = sprintf('every %d frames', n);
        if ~isempty(z.stepUm)
            zRel = (0:nPl-1) * z.stepUm;
        elseif hasSched && numel(unique(sched(:, 3))) == 1
            zRel = (0:nPl-1) * sched(1, 3);
        else
            zRel = nan(1, nPl);
        end
    elseif hasSched
        sched = sched(sched(:, 5) < nFrames, :);
        edges = [0, sched(:, 5)', nFrames];
        zRel = [0, cumsum(sched(:, 3))'];
        len = diff(edges);
        if numel(len) > 1
            typical = median(len(1:end-1));
            if len(end) > 2 * typical                    % recording ran on after the last move
                fprintf('    ! %d frames after the last z move; using the first %d\n', len(end), typical);
                edges(end) = edges(end-1) + typical;
            elseif len(end) < typical / 2                % stopped soon after the last move
                fprintf('    ! last plane has only %d frames; dropped\n', len(end));
                edges(end) = [];
                zRel(end) = [];
            end
        end
        src = 'knobby schedule';
    else
        error('%s.mat has no knobby schedule: set cfg.zstack.framesPerPlane.', sbx);
    end
end

function [s, keep, rHalf] = alignFrames(Y, Rg, z)
    % Frames of one plane: rigid sub-pixel shifts to an iterated template, then
    % frames far below the typical correlation with the template are dropped.
    % s [n 2] = [dy dx], keep [n 1], rHalf = correlation of the means of the odd
    % and even kept frames (band-passed): the noise floor of one plane.
    n = size(Y, 3);
    r0 = frameCorr(Y, mean(Y, 3));
    r0(isnan(r0)) = -Inf;
    T = mean(Y(:, :, r0 >= median(r0)), 3);    % start from the better half
    s = zeros(n, 2);
    A = Y;
    for it = 1:z.nIter
        Tf = regTemplate(T, Rg);
        for f = 1:n
            s(f, :) = regShift(Tf, Y(:, :, f), Rg);
        end
        A = shiftFrames(Y, s);
        T = fillNan(mean(A, 3, 'omitnan'));
    end
    r = frameCorr(A, T);
    r(isnan(r)) = -Inf;
    med = median(r);
    sd = 1.4826 * median(abs(r - med));
    keep = r >= med - z.outlierMAD * max(sd, eps);
    if nnz(keep) < ceil(n / 2)
        [~, o] = sort(r, 'descend');
        keep = false(n, 1);
        keep(o(1:ceil(n / 2))) = true;
    end
    k = find(keep);
    rHalf = corrValid(bandpass(mean(A(:, :, k(1:2:end)), 3, 'omitnan')), ...
        bandpass(mean(A(:, :, k(2:2:end)), 3, 'omitnan')));
end

function [s, adj] = alignPlanes(V, Rg)
    % Plane means to each other: outward from the middle plane, each plane is
    % aligned to the mean of its (up to) two already aligned neighbours on the
    % inner side, on band-passed images (depth changes the overall brightness).
    % s [nPl 2] = [dy dx] shifts; adj = correlation of adjacent planes afterwards.
    nPl = size(V, 3);
    B = zeros(size(V), 'single');
    for p = 1:nPl
        B(:, :, p) = bandpass(V(:, :, p));
    end
    s = zeros(nPl, 2);
    anchor = ceil(nPl / 2);
    done = false(1, nPl);
    done(anchor) = true;
    Ba = B;
    for p = [anchor+1:nPl, anchor-1:-1:1]
        nb = p - sign(p - anchor) * (1:2);
        nb = nb(nb >= 1 & nb <= nPl);
        nb = nb(done(nb));
        T = mean(Ba(:, :, nb), 3, 'omitnan');
        s(p, :) = regShift(regTemplate(T, Rg), B(:, :, p), Rg);
        Ba(:, :, p) = shiftFrames(B(:, :, p), s(p, :));
        done(p) = true;
    end
    adj = nan(1, max(nPl - 1, 0));
    for p = 1:nPl-1
        adj(p) = corrValid(Ba(:, :, p), Ba(:, :, p+1));
    end
end

function [c, s] = offsetMatch(off, Bs, Bb, Rg)
    % Planes p of Bs against planes p + off of Bb (band-passed stacks): mean
    % correlation after a rigid shift per pair, and the median shift. NaN if
    % fewer than max(3, half the planes) overlap.
    nS = size(Bs, 3);
    pB = (1:nS) + off;
    ok = pB >= 1 & pB <= size(Bb, 3);
    pS = find(ok);
    pB = pB(ok);
    c = NaN;
    s = [NaN NaN];
    if numel(pS) < max(3, ceil(nS / 2)), return, end
    sh = zeros(numel(pS), 2);
    r = zeros(1, numel(pS));
    for j = 1:numel(pS)
        sh(j, :) = regShift(regTemplate(Bb(:, :, pB(j)), Rg), Bs(:, :, pS(j)), Rg);
        r(j) = corrValid(Bb(:, :, pB(j)), shiftFrames(Bs(:, :, pS(j)), sh(j, :)));
    end
    c = mean(r, 'omitnan');
    s = median(sh, 1);
end

function S = alignToBase(S, Base, cfg)
    % Put stack S on the grid of Base: plane offset (planes are not moved, only
    % recorded) and one rigid xy shift (median over the overlapping planes) from
    % their registration channels.
    z = cfg.zstack;
    if S.regChannel ~= Base.regChannel || ~isequal(S.rc, Base.rc)
        fprintf(['  ! %s stack (channel %d, grid [%s]) and %s stack (channel %d, grid [%s]) ' ...
            'cannot be compared: not aligned\n'], S.color, S.regChannel, num2str(S.rc), ...
            Base.color, Base.regChannel, num2str(Base.rc));
        return
    end
    Gs = S.regVol;
    Gb = Base.regVol;
    [H, W, nS] = size(Gs);
    nB = size(Gb, 3);
    Rg = regSetup(H, W, z.maxShift);
    Bs = zeros(size(Gs), 'single');
    Bb = zeros(size(Gb), 'single');
    for p = 1:nS, Bs(:, :, p) = bandpass(Gs(:, :, p)); end
    for p = 1:nB, Bb(:, :, p) = bandpass(Gb(:, :, p)); end
    offsets = -z.maxPlaneOffset:z.maxPlaneOffset;
    corrByOffset = nan(size(offsets));
    shiftByOffset = nan(numel(offsets), 2);
    try                                           % offsets in parallel
        parfor (io = 1:numel(offsets), poolSize(z))
            [corrByOffset(io), shiftByOffset(io, :)] = offsetMatch(offsets(io), Bs, Bb, Rg);
        end
    catch ME
        if poolSize(z) == 0, rethrow(ME), end
        fprintf('  ! parallel stack alignment failed (%s); running serially\n', ME.message);
        for io = 1:numel(offsets)
            [corrByOffset(io), shiftByOffset(io, :)] = offsetMatch(offsets(io), Bs, Bb, Rg);
        end
    end
    best = struct('off', NaN, 'corr', -Inf, 'shift', [0 0]);
    [cBest, iBest] = max(corrByOffset);
    if ~isnan(cBest)
        best = struct('off', offsets(iBest), 'corr', cBest, 'shift', shiftByOffset(iBest, :));
    end
    if isnan(best.off)
        fprintf('  ! %s stack: too few overlapping planes with the %s stack; not aligned\n', S.color, Base.color);
        return
    end
    S.vol = shiftFrames(S.vol, repmat(best.shift, size(S.vol, 3), 1));
    S.regVol = shiftFrames(S.regVol, repmat(best.shift, size(S.regVol, 3), 1));
    S.valid = shiftFrames(single(S.valid), best.shift) > 0.999;
    S.toBase = struct('planeOffset', best.off, 'shift', best.shift, 'meanCorr', best.corr, ...
        'offsets', offsets, 'corrByOffset', corrByOffset);
    fprintf(['  %s stack -> %s stack grid: shift [%+.1f %+.1f] px; plane p of the %s stack ~ ' ...
        'plane p%+d of the %s stack (corr %.2f)\n'], S.color, Base.color, best.shift, ...
        S.color, best.off, Base.color, best.corr);
    if best.off == offsets(1) || best.off == offsets(end)
        fprintf('  ! plane offset at the search limit: raise cfg.zstack.maxPlaneOffset\n');
    end
end

function M = matchSession(st, iBase, mcPath, outDir, cfg)
    % Session depth, matched separately for each colour:
    %   green  session mean image (ConcatenatedMovie_MC) vs the green planes
    %   red    red reference on the session grid (ref_field_MC_registeration.tif,
    %          from sbx_method.registerReference) vs the red planes
    % Each: stack cropped to the session rectangle, rigid shift per plane,
    % band-passed correlation; best plane = depth. Every green depth is compared
    % with every red depth; a difference above cfg.zstack.depthTolPlanes is flagged.
    % Stacks go on the session grid with the green match's shift (a stack that
    % has no green match, e.g. a red-only stack, with its own red match's shift).
    % Depth-matched red reference: red planes at the green depth when they can
    % be mapped to it, else at the red depth.
    z = cfg.zstack;
    M = [];
    sr = sbx_method.cropOut(mcPath);
    if numel(sr) ~= 4
        fprintf('  ! session motion correction has no crop record: stacks not matched\n');
        return
    end
    sm = single(getfield(load(shiftsFile(mcPath), 'meanImg'), 'meanImg'));
    rc = st(iBase).rc;
    rows = (sr(1):sr(3)) - rc(1) + 1;
    cols = (sr(2):sr(4)) - rc(2) + 1;
    [H, W] = size(st(iBase).valid);
    if rows(1) < 1 || cols(1) < 1 || rows(end) > H || cols(end) > W ...
            || ~isequal(size(sm), [numel(rows) numel(cols)])
        fprintf('  ! session rectangle [%s] (mean image %dx%d) is not inside the stack grid [%s]: not matched\n', ...
            num2str(sr), size(sm, 1), size(sm, 2), num2str(rc));
        return
    end

    % session images per colour
    redRefPath = fullfile(fileparts(mcPath), 'ref_field_MC_registeration.tif');
    redRef = [];
    if isfile(redRefPath)
        redRef = single(imread(redRefPath));
        if ~isequal(size(redRef), size(sm))
            fprintf('  ! %s is %dx%d, the session %dx%d: red depth not matched\n', ...
                'ref_field_MC_registeration.tif', size(redRef, 1), size(redRef, 2), size(sm, 1), size(sm, 2));
            redRef = [];
        else
            redRef(redRef == 0) = NaN;            % not covered after the registration
        end
    else
        fprintf('  ! no ref_field_MC_registeration.tif (red reference on the session grid): red depth not matched\n');
    end
    sess = struct('color', {'green', 'red'}, 'img', {sm, redRef}, ...
        'channel', {cfg.funcChannel, cfg.refChannel}, 'against', {'session mean', 'red reference'});

    % depth of every stack channel that has a session image of its colour
    Rg = regSetup(numel(rows), numel(cols), z.matchMaxShift);
    order = [iBase, setdiff(1:numel(st), iBase)];
    matches = struct('color', {}, 'stack', {}, 'stackColor', {}, 'channel', {}, 'against', {}, ...
        'corrByPlane', {}, 'bestPlane', {}, 'bestPlaneSubpixel', {}, 'depth_um', {}, ...
        'atStackEnd', {}, 'shift', {}, 'shiftByPlane', {});
    for c = 1:numel(sess)
        if isempty(sess(c).img), continue, end
        for k = order
            if st(k).outChannel ~= sess(c).channel, continue, end   % each stack in its own colour
            if ~isequal(st(k).rc, rc)
                fprintf('  ! %s stack is on another grid: its %s depth is not matched\n', st(k).color, sess(c).color);
                continue
            end
            [r, best, sub, depth, s, sh] = depthMatch(sess(c).img, st(k).vol(rows, cols, :), Rg, st(k).zRel_um, poolSize(z));
            nPl = numel(r);
            m = struct('color', sess(c).color, 'stack', k, 'stackColor', st(k).color, ...
                'channel', sess(c).channel, 'against', sess(c).against, 'corrByPlane', r, ...
                'bestPlane', best, 'bestPlaneSubpixel', best + sub, 'depth_um', depth, ...
                'atStackEnd', best == 1 || best == nPl, 'shift', s, 'shiftByPlane', sh);
            matches(end+1) = m; %#ok<AGROW>
            fprintf(['  %-5s depth (%s stack vs %s): plane %d of %d (%+.1f um), ' ...
                'corr %.2f (other planes median %.2f), shift [%+.1f %+.1f] px\n'], sess(c).color, ...
                st(k).color, sess(c).against, best, nPl, depth, r(best), ...
                median(r(setdiff(1:nPl, best)), 'omitnan'), s);
            if any(abs(s) >= z.matchMaxShift - 1)
                fprintf(2, '  ! shift at the search limit (matchMaxShift = %g px): this match is probably wrong\n', z.matchMaxShift);
            end
            if m.atStackEnd
                fprintf('  ! best plane is the first / last one: the session may lie outside the stack\n');
            end
            if ~st(k).zMoved
                fprintf('  ! the %s stack may not have moved in z: this depth is not reliable\n', st(k).color);
            end
        end
    end
    if isempty(matches)
        fprintf('  ! no stack could be matched to the session\n');
        return
    end
    G = matches(strcmp({matches.color}, 'green'));
    R = matches(strcmp({matches.color}, 'red'));

    % green vs red depth
    cmp = struct('greenStack', {}, 'redStack', {}, 'diffPlanes', {}, 'diff_um', {}, 'agree', {});
    for gi = 1:numel(G)
        for ri = 1:numel(R)
            [dP, dUm] = depthDiff(G(gi), R(ri), st, iBase);
            agree = abs(dP) <= z.depthTolPlanes;
            cmp(end+1) = struct('greenStack', G(gi).stackColor, 'redStack', R(ri).stackColor, ...
                'diffPlanes', dP, 'diff_um', dUm, 'agree', agree); %#ok<AGROW>
            pair = sprintf('green (%s stack, plane %.1f) vs red (%s stack, plane %.1f)', ...
                G(gi).stackColor, G(gi).bestPlaneSubpixel, R(ri).stackColor, R(ri).bestPlaneSubpixel);
            if isnan(dP)
                fprintf('  ! %s: stacks not aligned and z unknown, depths cannot be compared\n', pair);
            elseif agree
                fprintf('  o depths agree, %s: red %+.1f planes (%+.1f um) from green\n', pair, dP, dUm);
            else
                fprintf(2, ['  ! DEPTH MISMATCH, %s: red is %+.1f planes (%+.1f um) from green ' ...
                    '(tolerance %g planes).\n    The red reference recording may be at another depth, ' ...
                    'or its registration to the session is off: compare merged_channel.tif with ' ...
                    'z_stack\\merged_channel_zstack.tif\n'], pair, dP, dUm, z.depthTolPlanes);
            end
        end
    end
    if isempty(G), fprintf('  ! no green depth (no stack with channel %d)\n', cfg.funcChannel); end
    if isempty(R) && ~isempty(redRef), fprintf('  ! no red depth (no stack with channel %d)\n', cfg.refChannel); end

    % every stack on the session grid (same pixels as ConcatenatedMovie_MC.tif)
    toSession = @(V, s) shiftFrames(V(rows, cols, :), repmat(s, size(V, 3), 1));
    placed = struct('stack', {}, 'shift', {}, 'from', {});
    sessVol = cell(1, numel(st));              % per stack: its channels on the session grid
    for k = 1:numel(st)
        s = [];
        if ~isempty(G) && onMatchedGrid(k, G(1).stack, iBase, st, rc)
            s = G(1).shift;
            from = sprintf('the green match (%s stack)', G(1).stackColor);
            if k ~= G(1).stack
                from = [from ', through the stack alignment'];
            end
        else
            rk = R([R.stack] == k);
            if ~isempty(rk)
                s = rk(1).shift;
                from = 'its own red match';
            end
        end
        if isempty(s)
            fprintf('  ! %s stack has no match to the session: not put on the session grid\n', st(k).color);
            continue
        end
        sessVol{k} = toSession(st(k).vol, s);
        writeStack16(fullfile(outDir, ['zstack_' st(k).color '_session.tif']), sessVol{k});
        placed(end+1) = struct('stack', st(k).color, 'shift', s, 'from', from); %#ok<AGROW>
        fprintf('  o %s stack on the session grid: shift [%+.1f %+.1f] px from %s\n', st(k).color, s, from);
    end

    % depth-matched images: planes around the depth +- matchHalfWidth
    hw = z.matchHalfWidth;
    plG = [];
    if ~isempty(G)
        g = G(1);
        plG = max(1, g.bestPlane - hw):min(st(g.stack).nPlanes, g.bestPlane + hw);
        Vg = st(g.stack).vol;
        writeStack16(fullfile(outDir, 'zstack_green_matched.tif'), toSession(mean(Vg(:, :, plG), 3, 'omitnan'), g.shift));
    end
    redFile = '';
    redStack = '';
    pr = [];
    redFrom = '';
    sRed = [];
    if ~isempty(G)                                 % red planes at the green depth
        for k = order
            if st(k).outChannel == cfg.refChannel && onMatchedGrid(k, G(1).stack, iBase, st, rc)
                pr = mapPlanes(plG, k, G(1).stack, iBase, st);
                if ~isempty(pr)
                    kR = k; sRed = G(1).shift; redFrom = 'green depth';
                    break
                end
            end
        end
    end
    if isempty(pr) && ~isempty(R)                  % else at the red depth
        rr = R(1);
        kR = rr.stack;
        pr = max(1, rr.bestPlane - hw):min(st(kR).nPlanes, rr.bestPlane + hw);
        sRed = rr.shift;
        redFrom = 'red depth';
    end
    if isempty(pr)
        fprintf('  ! no red planes could be placed on the session: no depth-matched red reference\n');
    else
        Vr = st(kR).vol;
        redMatched = toSession(mean(Vr(:, :, pr), 3, 'omitnan'), sRed);
        redFile = 'zstack_red_matched.tif';
        redStack = st(kR).sbx;
        writeStack16(fullfile(outDir, redFile), redMatched);
        merged = imfuse(fillNan(sm), fillNan(redMatched), 'falsecolor', 'Scaling', 'joint', ...
            'ColorChannels', [2 1 0]);
        imwrite(merged, fullfile(outDir, 'merged_channel_zstack.tif'));
        fprintf('  o depth-matched red reference at the %s: %s stack planes %s -> %s\n', ...
            redFrom, st(kR).color, mat2str(pr), redFile);
    end

    % red / green overlay per plane on the session grid (covers a red-only stack
    % placed through its own red match)
    onSession = ~cellfun(@isempty, sessVol);
    mergedStackMovie(fullfile(outDir, 'zstack_merged_session.tif'), st, iBase, cfg, onSession, sessVol);

    M = struct('session', mcPath, 'sessionRect', sr, 'redReference', '', ...
        'green', G, 'red', R, ...             % per matched stack channel: depth, corr per plane, shift
        'comparison', cmp, 'depthTolPlanes', z.depthTolPlanes, ...
        'sessionGrid', placed, ...              % shift used to put each stack on the session grid
        'greenPlanes', plG, 'redStack', redStack, 'redPlanes', pr, 'redDepthFrom', redFrom, ...
        'redFile', redFile);
    if ~isempty(redRef), M.redReference = redRefPath; end
end

function [r, best, sub, depth, s, sh] = depthMatch(img, V, Rg, zRel, nW)
    % img (session image) against every plane of V (already cropped to it):
    % rigid shift per plane, band-passed correlation; best plane, its parabolic
    % sub-plane offset, depth (um, interpolated in zRel) and shift. Planes in
    % parallel on up to nW workers (0 = serial).
    nPl = size(V, 3);
    Bs = bandpass(img);
    Tf = regTemplate(Bs, Rg);
    sh = zeros(nPl, 2);
    r = nan(1, nPl);
    try
        parfor (p = 1:nPl, nW)
            [sh(p, :), r(p)] = matchPlane(Tf, Bs, V(:, :, p), Rg);
        end
    catch ME
        if nW == 0, rethrow(ME), end
        fprintf('  ! parallel depth match failed (%s); running serially\n', ME.message);
        for p = 1:nPl
            [sh(p, :), r(p)] = matchPlane(Tf, Bs, V(:, :, p), Rg);
        end
    end
    [rBest, best] = max(r);
    sub = 0;
    if best > 1 && best < nPl
        sub = subpix(r(best-1), rBest, r(best+1));
    end
    depth = zRel(best);
    if nPl > 1
        depth = interp1(1:nPl, zRel, best + sub);
    end
    s = sh(best, :);
end

function [s, r] = matchPlane(Tf, Bs, P, Rg)
    % one plane P against the band-passed session image Bs (template Tf)
    Bp = bandpass(P);
    s = regShift(Tf, Bp, Rg);
    r = corrValid(Bs, shiftFrames(Bp, s));
end

function [dP, dUm] = depthDiff(g, r, st, iBase)
    % Red depth minus green depth, in planes and um. Same stack: plane numbers.
    % Different stacks: in the base stack's plane numbers if they were aligned
    % (toBase.planeOffset), else from the z of each plane (NaN if unknown).
    step = median(abs(diff(st(g.stack).zRel_um)));
    if g.stack == r.stack
        dP = r.bestPlaneSubpixel - g.bestPlaneSubpixel;
    else
        pg = basePlane(g.bestPlaneSubpixel, g.stack, st, iBase);
        pr = basePlane(r.bestPlaneSubpixel, r.stack, st, iBase);
        if ~isnan(pg) && ~isnan(pr)
            dP = pr - pg;
        else
            dP = (r.depth_um - g.depth_um) / step;
        end
    end
    dUm = dP * step;
end

function p = basePlane(p, k, st, iBase)
    % plane p of stack k in the plane numbers of the base stack (NaN if not aligned)
    if k ~= iBase
        if isempty(st(k).toBase)
            p = NaN;
        else
            p = p + st(k).toBase.planeOffset;
        end
    end
end

function tf = onMatchedGrid(k, iM, iBase, st, rc)
    % True if stack k shares the pixel grid of the matched stack iM (itself, or
    % aligned to it through the base stack).
    tf = isequal(st(k).rc, rc) && (k == iM ...
        || (k == iBase && ~isempty(st(iM).toBase)) ...
        || (iM == iBase && ~isempty(st(k).toBase)));
end

function pr = mapPlanes(pl, k, iM, iBase, st)
    % Planes of stack k at the depth of planes pl of the matched stack iM; [] if
    % the two stacks were not aligned. toBase.planeOffset: plane p of a stack ~
    % plane p + offset of the base stack.
    nk = st(k).nPlanes;
    if k == iM
        pr = pl;
    elseif k == iBase && ~isempty(st(iM).toBase)
        pr = pl + st(iM).toBase.planeOffset;
    elseif iM == iBase && ~isempty(st(k).toBase)
        pr = pl - st(k).toBase.planeOffset;
    else
        pr = [];
    end
    pr = pr(pr >= 1 & pr <= nk);
end

function mergedStackMovie(path, st, iBase, cfg, usable, vols)
    % Red / green overlay of the two stacks, one RGB page per plane (tif): red =
    % the red stack, green = the green stack. usable(k): stack k is on this grid;
    % vols{k}: its volume on it. Planes are paired through the plane offset
    % between the stacks when they were aligned, else by plane number (same
    % knobby schedule).
    [~, nm] = fileparts(path);
    order = [iBase, setdiff(1:numel(st), iBase)];
    kR = order(find(arrayfun(@(k) usable(k) && st(k).outChannel == cfg.refChannel, order), 1));
    kG = order(find(arrayfun(@(k) usable(k) && st(k).outChannel == cfg.funcChannel, order), 1));
    if isempty(kR) || isempty(kG)
        miss = {'red', 'green'};
        miss = miss([isempty(kR), isempty(kG)]);
        fprintf('  ! no %s stack on this grid: no %s.tif\n', strjoin(miss, ' / '), nm);
        return
    end
    [pr, pg, how] = planePairs(kR, kG, st, iBase);
    R = scale01(vols{kR}(:, :, pr));
    Gr = scale01(vols{kG}(:, :, pg));
    rgb = uint8(255 * cat(4, R, Gr, zeros(size(R), 'single')));   % H x W x n x 3
    rgb = permute(rgb, [1 2 4 3]);                                 % H x W x 3 x n
    imwrite(rgb(:, :, :, 1), path);
    for p = 2:size(rgb, 4)
        imwrite(rgb(:, :, :, p), path, 'WriteMode', 'append');
    end
    fprintf('  o %s.tif: red / green overlay, %d planes paired %s\n', nm, numel(pr), how);
end

function [pr, pg, how] = planePairs(kR, kG, st, iBase)
    % Planes of the red stack kR and the green stack kG at the same depth.
    % toBase.planeOffset: plane p of a stack ~ plane p + offset of the base stack.
    nR = st(kR).nPlanes;
    pr = 1:nR;
    if kR == kG
        pg = pr;
        how = '(same stack)';
    elseif kR == iBase && ~isempty(st(kG).toBase)
        pg = pr - st(kG).toBase.planeOffset;
        how = sprintf('by the stack alignment (offset %+d)', st(kG).toBase.planeOffset);
    elseif kG == iBase && ~isempty(st(kR).toBase)
        pg = pr + st(kR).toBase.planeOffset;
        how = sprintf('by the stack alignment (offset %+d)', st(kR).toBase.planeOffset);
    else
        pg = pr;
        how = 'by plane number (stacks not aligned to each other)';
    end
    ok = pg >= 1 & pg <= st(kG).nPlanes;
    pr = pr(ok);
    pg = pg(ok);
end

function V = scale01(V)
    % 0..1 by the 1st and 99.5th percentile of the whole stack (one scale for all
    % planes, so brightness changes with depth stay visible); NaN -> 0
    v = V(isfinite(V));
    if isempty(v)
        V(:) = 0;
        return
    end
    v = sort(v(1:max(1, floor(numel(v) / 2e6)):end));
    lo = v(max(1, round(0.01 * numel(v))));
    hi = v(max(1, round(0.995 * numel(v))));
    V = (V - lo) / max(hi - lo, eps('single'));
    V(~isfinite(V)) = 0;
    V = min(max(V, 0), 1);
end

%% registration helpers (z stacks)

function Rg = regSetup(H, W, maxShift)
    % Edge taper, Gaussian smoothing of the phase correlation (1.15 px, as Suite2p)
    % and the lags outside maxShift, for images of H x W.
    Rg.taper = taper1(H) * taper1(W)';
    fy = ifftshift((0:H-1) - floor(H / 2))' / H;
    fx = ifftshift((0:W-1) - floor(W / 2)) / W;
    Rg.G = single(exp(-2 * pi^2 * 1.15^2 * (fy.^2 + fx.^2)));
    dr = min(0:H-1, H:-1:1)';
    dc = min(0:W-1, W:-1:1);
    Rg.outside = dr > maxShift | dc > maxShift;
end

function t = taper1(n)
    t = ones(n, 1, 'single');
    k = max(1, round(0.08 * n));
    ramp = single(0.5 * (1 - cos(pi * (1:k)' / (k + 1))));
    t(1:k) = ramp;
    t(end-k+1:end) = flipud(ramp);
end

function Tf = regTemplate(T, Rg)
    T = fillNan(single(T));
    Tf = fft2(Rg.taper .* (T - mean(T(:))));
end

function s = regShift(Tf, img, Rg)
    % [dy dx] that moves img onto the template (out(y,x) = in(y-dy, x-dx)):
    % phase correlation, smoothed, parabolic sub-pixel peak.
    img = fillNan(single(img));
    X = fft2(Rg.taper .* (img - mean(img(:))));
    C = Tf .* conj(X);
    C = C ./ (abs(C) + eps('single')) .* Rg.G;
    c = real(ifft2(C));
    c(Rg.outside) = -Inf;
    [pk, i] = max(c(:));
    [H, W] = size(c);
    [iy, ix] = ind2sub([H W], i);
    oy = subpix(c(mod(iy - 2, H) + 1, ix), pk, c(mod(iy, H) + 1, ix));
    ox = subpix(c(iy, mod(ix - 2, W) + 1), pk, c(iy, mod(ix, W) + 1));
    dy = iy - 1 + oy;
    dx = ix - 1 + ox;
    if dy > H / 2, dy = dy - H; end
    if dx > W / 2, dx = dx - W; end
    s = double([dy dx]);
end

function o = subpix(a, p, b)
    % parabolic offset of the peak p between its neighbours a (before) and b (after)
    o = 0;
    den = a - 2 * p + b;
    if isfinite(a) && isfinite(b) && den < 0
        o = 0.5 * (a - b) / den;
    end
end

function A = shiftFrames(Y, s)
    % Shift every page of Y by s(f,:) = [dy dx] (bilinear); uncovered pixels NaN.
    % Pages may already hold NaN (pixels no frame covered): imtranslate takes
    % only finite images, so those are shifted as 0 and, with a mask shifted the
    % same way, set back to NaN wherever the interpolation touched them.
    A = Y;
    for f = 1:size(Y, 3)
        if all(s(f, :) == 0)
            continue
        end
        t = [s(f, 2) s(f, 1)];
        y = Y(:, :, f);
        ok = isfinite(y);
        if all(ok(:))
            A(:, :, f) = imtranslate(y, t, 'linear', 'FillValues', NaN);
        else
            y(~ok) = 0;
            a = imtranslate(y, t, 'linear', 'FillValues', NaN);
            v = imtranslate(single(ok), t, 'linear', 'FillValues', 0);
            a(v < 0.999) = NaN;
            A(:, :, f) = a;
        end
    end
end

function b = bandpass(img)
    % Cells kept, depth / illumination gradients and pixel noise removed; NaN stays NaN.
    img = single(img);
    m = ~isfinite(img);
    f = fillNan(img);
    b = imgaussfilt(f, 1) - imgaussfilt(f, 10);
    b(m) = NaN;
end

function img = fillNan(img)
    m = ~isfinite(img);
    if any(m(:))
        v = img(~m);
        if isempty(v)
            img(:) = 0;
        else
            img(m) = median(v);
        end
    end
end

function r = frameCorr(Y, T)
    % band-passed correlation of every page of Y with T
    Tb = bandpass(T);
    r = zeros(size(Y, 3), 1);
    for f = 1:size(Y, 3)
        r(f) = corrValid(bandpass(Y(:, :, f)), Tb);
    end
end

function r = corrValid(a, b)
    % Pearson correlation over the pixels finite in both
    m = isfinite(a) & isfinite(b);
    r = NaN;
    if nnz(m) < 10, return, end
    a = double(a(m)) - mean(double(a(m)));
    b = double(b(m)) - mean(double(b(m)));
    d = sqrt(sum(a.^2) * sum(b.^2));
    if d > 0, r = sum(a .* b) / d; end
end

function writeStack16(path, V)
    % uint16 tif, one page per plane; NaN (uncovered) -> 0
    V(~isfinite(V)) = 0;
    V = uint16(min(max(V, 0), 65535));
    imwrite(V(:, :, 1), path);
    for p = 2:size(V, 3)
        imwrite(V(:, :, p), path, 'WriteMode', 'append');
    end
end

